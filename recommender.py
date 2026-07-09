"""
Project 3 — AI Recommendation Logic: Tech Stack Recommender
DecodeLabs Industrial Training Kit | Batch 2026

ARCHITECTURE: 4-STEP RANKING PIPELINE (per brief)
────────────────────────────────────────────────────
Step 1  INGESTION   — Capture user state (3+ skill inputs)
Step 2  SCORING     — TF-IDF vectorise → Cosine Similarity per role
Step 3  SORTING     — Descending by score (most relevant first)
Step 4  FILTERING   — Truncate to Top-N (prevents choice overload)

WHY TF-IDF over binary Jaccard overlap?
    Binary vectors treat 'python' and 'machine_learning' identically.
    TF-IDF penalises generic high-frequency terms (IDF component) and
    rewards rare, specific skills that carry more signal about a role.

WHY COSINE SIMILARITY over Euclidean distance?
    Euclidean measures absolute distance — it is sensitive to vector
    magnitude. Two identical-orientation vectors of different length
    (e.g. a long job description vs. a short one) get a high distance.
    Cosine measures only the ANGLE between vectors, making it magnitude-
    invariant and the industry standard for text similarity.

COLD START BYPASS (brief slide 15):
    User Cold Start = profile vector of zeros → similarity = 0 for all.
    Fix: Onboarding survey forces the ingestion step by prompting the
    user to select at least 3 skills before scoring begins.

NO EXTERNAL ML LIBRARIES — TF-IDF and Cosine are implemented from
    scratch using only Python's math module, matching the brief's
    emphasis on understanding the logic skeleton.
"""

import math
import re
from collections import Counter


# ══════════════════════════════════════════════════════════════
# KNOWLEDGE BASE — Job Roles as items (the "dataset")
# Each role is defined by its required skill tags.
# These tags form the VOCABULARY of our vector space.
# Items and user inputs MUST share the same vocabulary —
# any naming mismatch will cause similarity math to fail (brief slide 6).
# ══════════════════════════════════════════════════════════════

JOB_ROLES = {
    "Data Scientist": {
        "tags": ["python","sql","machine_learning","statistics","data_analysis",
                 "pandas","numpy","visualization","jupyter","scikit_learn"],
        "description": "Extracts insights from data using statistical models.",
        "salary":      "₹8–20 LPA",
        "companies":   ["Google","Amazon","Flipkart","Swiggy"],
    },
    "ML Engineer": {
        "tags": ["python","machine_learning","tensorflow","pytorch","mlops",
                 "docker","apis","algorithms","deep_learning","model_deployment"],
        "description": "Builds and deploys production-grade ML systems.",
        "salary":      "₹12–30 LPA",
        "companies":   ["OpenAI","Meta","Microsoft","Ola"],
    },
    "AI Engineer": {
        "tags": ["python","machine_learning","nlp","computer_vision","tensorflow",
                 "algorithms","research","apis","transformers","deep_learning"],
        "description": "Designs intelligent systems using cutting-edge AI research.",
        "salary":      "₹15–35 LPA",
        "companies":   ["Anthropic","DeepMind","NVIDIA","Juspay"],
    },
    "Backend Developer": {
        "tags": ["python","java","sql","apis","databases","rest","docker",
                 "microservices","nodejs","spring"],
        "description": "Builds server-side logic, APIs, and databases.",
        "salary":      "₹6–18 LPA",
        "companies":   ["Infosys","TCS","Razorpay","Zepto"],
    },
    "DevOps Engineer": {
        "tags": ["docker","kubernetes","aws","ci_cd","linux","automation",
                 "monitoring","git","terraform","ansible"],
        "description": "Bridges development and operations to accelerate delivery.",
        "salary":      "₹8–22 LPA",
        "companies":   ["AWS","Cloudera","PhonePe","Freshworks"],
    },
    "Cloud Architect": {
        "tags": ["aws","azure","cloud","terraform","kubernetes","networking",
                 "security","automation","gcp","infrastructure"],
        "description": "Designs scalable, secure cloud infrastructure.",
        "salary":      "₹18–40 LPA",
        "companies":   ["AWS","Google Cloud","Azure","Wipro"],
    },
    "Data Engineer": {
        "tags": ["python","sql","spark","airflow","databases","etl","cloud",
                 "bigdata","kafka","hadoop"],
        "description": "Builds pipelines that move and transform data at scale.",
        "salary":      "₹8–22 LPA",
        "companies":   ["Databricks","Snowflake","Dunzo","Meesho"],
    },
    "Frontend Developer": {
        "tags": ["javascript","react","css","html","typescript","ux",
                 "apis","git","nextjs","webpack"],
        "description": "Crafts interactive user interfaces for the web.",
        "salary":      "₹5–15 LPA",
        "companies":   ["Figma","Shopify","Zomato","Cred"],
    },
    "Cybersecurity Analyst": {
        "tags": ["networking","security","linux","python","penetration_testing",
                 "firewalls","cryptography","monitoring","incident_response","siem"],
        "description": "Protects systems and data from digital threats.",
        "salary":      "₹6–18 LPA",
        "companies":   ["CrowdStrike","Palo Alto","ISRO","DRDO"],
    },
    "Product Manager": {
        "tags": ["product_strategy","data_analysis","ux","apis","sql",
                 "agile","roadmapping","stakeholder_management","wireframing","research"],
        "description": "Defines product vision and drives cross-functional execution.",
        "salary":      "₹12–28 LPA",
        "companies":   ["Atlassian","Notion","Paytm","BrowserStack"],
    },
}

# Skill alias map — normalises common variations so vocabulary stays consistent
ALIASES = {
    "ml":                  "machine_learning",
    "deep learning":       "deep_learning",
    "computer vision":     "computer_vision",
    "natural language processing": "nlp",
    "ci/cd":               "ci_cd",
    "node":                "nodejs",
    "node.js":             "nodejs",
    "react.js":            "react",
    "next.js":             "nextjs",
    "big data":            "bigdata",
    "gcp":                 "gcp",
    "azure":               "azure",
    "cloud computing":     "cloud",
    "data structures":     "algorithms",
    "machine learning":    "machine_learning",
    "scikit learn":        "scikit_learn",
    "scikit-learn":        "scikit_learn",
}


# ══════════════════════════════════════════════════════════════
# STEP 0 — VOCABULARY & TF-IDF ENGINE
# Built once at startup from the full item corpus.
# ══════════════════════════════════════════════════════════════

def build_tfidf_engine(roles: dict):
    """
    Compute IDF weights from the job-role corpus.
    IDF(t) = log( N / df(t) )
    where df(t) = number of roles that contain term t.
    """
    corpus = [role["tags"] for role in roles.values()]
    N = len(corpus)

    df = Counter()
    for doc in corpus:
        for term in set(doc):
            df[term] += 1

    idf = {term: math.log(N / count) for term, count in df.items()}
    return idf


def tfidf_vector(tags: list, idf: dict) -> dict:
    """
    Convert a list of skill tags into a TF-IDF weighted vector.
    TF(t) = count(t) / total_terms_in_document
    Weight(t) = TF(t) × IDF(t)
    """
    tf = Counter(tags)
    total = len(tags)
    return {
        term: (tf[term] / total) * idf.get(term, 0.0)
        for term in tags
        if term in idf
    }


def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    """
    cos(θ) = (A · B) / (||A|| × ||B||)
    Magnitude-invariant: measures angular alignment, not absolute distance.
    Returns 0.0 if either vector is zero (cold start safeguard).
    """
    dot     = sum(vec_a.get(t, 0.0) * vec_b.get(t, 0.0) for t in vec_a)
    norm_a  = math.sqrt(sum(v**2 for v in vec_a.values()))
    norm_b  = math.sqrt(sum(v**2 for v in vec_b.values()))
    return dot / (norm_a * norm_b) if norm_a > 0 and norm_b > 0 else 0.0


def normalise_skill(raw: str) -> str:
    """Lowercase, strip, apply alias map, replace spaces with underscores."""
    clean = raw.strip().lower()
    clean = ALIASES.get(clean, clean)
    return re.sub(r"\s+", "_", clean)


# ══════════════════════════════════════════════════════════════
# THE 4-STEP PIPELINE
# ══════════════════════════════════════════════════════════════

def step1_ingestion() -> list:
    """
    Step 1: Ingestion — Capture user state.
    Minimum 3 skills required for sufficient data density (brief p.12).
    Cold Start bypass: the prompt itself forces profile creation.
    """
    print("\n[ STEP 1 ] INGESTION — Build Your Skill Profile")
    print("─" * 50)
    print("  Enter your skills one per line.")
    print("  Examples: python, sql, docker, machine_learning")
    print("  Press ENTER on a blank line when done (min 3).\n")

    skills = []
    while True:
        raw = input(f"  Skill {len(skills)+1}: ").strip()
        if raw == "":
            if len(skills) < 3:
                print(f"  ⚠  At least 3 skills required ({len(skills)} so far). Keep going.")
                continue
            break
        norm = normalise_skill(raw)
        if norm in skills:
            print(f"  '{norm}' already added.")
        else:
            skills.append(norm)
            print(f"  ✓ Added: {norm}")

    print(f"\n  Profile ingested: {skills}")
    return skills


def step2_scoring(user_skills: list, idf: dict, role_vecs: dict) -> list:
    """
    Step 2: Scoring — Run cosine similarity for every role.
    Returns a list of (role_name, score) tuples.
    """
    print("\n[ STEP 2 ] SCORING — Cosine Similarity Engine")
    print("─" * 50)

    user_vec = tfidf_vector(user_skills, idf)

    if not user_vec:
        print("  ⚠  No skills matched the vocabulary. Cold Start fallback → trending roles.")
        return []

    scores = []
    for role, vec in role_vecs.items():
        score = cosine_similarity(user_vec, vec)
        scores.append((role, round(score, 4)))
        print(f"  {score:.4f}  {role}")

    return scores


def step3_sorting(scores: list) -> list:
    """
    Step 3: Sorting — Descending by cosine score.
    Highest angular alignment (most relevant) rises to the top.
    """
    print("\n[ STEP 3 ] SORTING — Ranked by similarity score")
    print("─" * 50)
    ranked = sorted(scores, key=lambda x: x[1], reverse=True)
    for i, (role, score) in enumerate(ranked, 1):
        bar = "█" * int(score * 30)
        print(f"  {i:2}.  {score:.4f}  {bar}  {role}")
    return ranked


def step4_filtering(ranked: list, roles_db: dict, top_n: int = 3) -> list:
    """
    Step 4: Filtering — Truncate to Top-N (prevents choice overload).
    """
    print(f"\n[ STEP 4 ] FILTERING — Top {top_n} Recommendations")
    print("═" * 54)

    results = ranked[:top_n]

    for rank, (role_name, score) in enumerate(results, 1):
        role = roles_db[role_name]
        pct  = int(score * 100)
        print(f"\n  #{rank}  {role_name.upper()}")
        print(f"       Match:       {pct}% alignment")
        print(f"       Description: {role['description']}")
        print(f"       Salary:      {role['salary']}")
        print(f"       Companies:   {', '.join(role['companies'])}")
        print(f"       Key skills:  {', '.join(role['tags'][:5])}")

    return results


# ══════════════════════════════════════════════════════════════
# MAIN — Wire the pipeline
# ══════════════════════════════════════════════════════════════

def run():
    print("=" * 54)
    print("  DecodeLabs — Project 3: AI Recommendation Logic")
    print("       Tech Stack Recommender · TF-IDF Engine")
    print("=" * 54)

    # Pre-compute TF-IDF engine from the role corpus (done once)
    idf = build_tfidf_engine(JOB_ROLES)
    role_vecs = {name: tfidf_vector(data["tags"], idf)
                 for name, data in JOB_ROLES.items()}

    print(f"\n  Vocabulary size: {len(idf)} unique terms")
    print(f"  Item corpus:     {len(JOB_ROLES)} job roles\n")

    # 4-step pipeline
    user_skills = step1_ingestion()

    if not user_skills:
        print("\n  Cold Start: Showing trending roles instead.")
        trending = list(JOB_ROLES.keys())[:3]
        for t in trending:
            print(f"  → {t}")
        return

    scores  = step2_scoring(user_skills, idf, role_vecs)
    ranked  = step3_sorting(scores)
    results = step4_filtering(ranked, JOB_ROLES, top_n=3)

    print("\n" + "=" * 54)
    print("  Pipeline complete. Your career path is mapped.")
    print("=" * 54)


if __name__ == "__main__":
    run()
