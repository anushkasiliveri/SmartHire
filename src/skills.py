"""Skill dictionary with synonyms + skill extraction."""
import re

# canonical skill -> list of aliases
SKILLS = {
    "python": ["python", "py"],
    "java": ["java", "core java"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp"],
    "sql": ["sql", "mysql", "postgresql", "postgres", "sqlite", "t-sql"],
    "nosql": ["nosql", "mongodb", "cassandra", "redis"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "react": ["react", "reactjs", "react.js"],
    "angular": ["angular", "angularjs"],
    "node.js": ["node.js", "nodejs", "node"],
    "django": ["django"],
    "flask": ["flask"],
    "spring boot": ["spring boot", "springboot", "spring"],
    "rest api": ["rest api", "rest", "restful", "api"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "neural networks", "cnn", "rnn", "lstm"],
    "nlp": ["nlp", "natural language processing", "text mining"],
    "computer vision": ["computer vision", "opencv", "image processing"],
    "tensorflow": ["tensorflow", "keras"],
    "pytorch": ["pytorch", "torch"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "data analysis": ["data analysis", "data analytics", "eda"],
    "data visualization": ["data visualization", "matplotlib", "seaborn", "plotly"],
    "statistics": ["statistics", "statistical analysis", "hypothesis testing"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "excel": ["excel", "advanced excel", "vlookup", "pivot tables"],
    "hadoop": ["hadoop", "hdfs", "mapreduce"],
    "spark": ["spark", "pyspark"],
    "aws": ["aws", "amazon web services", "ec2", "s3"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "docker": ["docker", "containers"],
    "kubernetes": ["kubernetes", "k8s"],
    "git": ["git", "github", "gitlab"],
    "linux": ["linux", "unix", "bash", "shell scripting"],
    "ci/cd": ["ci/cd", "jenkins", "github actions", "devops"],
    "testing": ["testing", "selenium", "junit", "pytest", "unit testing", "manual testing"],
    "networking": ["networking", "tcp/ip", "routing", "cisco"],
    "cybersecurity": ["cybersecurity", "network security", "penetration testing", "siem"],
    "recruitment": ["recruitment", "talent acquisition", "sourcing", "onboarding"],
    "communication": ["communication", "teamwork", "leadership", "presentation"],
    "agile": ["agile", "scrum", "jira"],
}

_PATTERNS = {}
for canon, aliases in SKILLS.items():
    for alias in aliases:
        _PATTERNS[alias] = canon


def _alias_regex(alias: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9+#])" + re.escape(alias) + r"(?![a-z0-9+#])")


_COMPILED = [(_alias_regex(a), c) for a, c in _PATTERNS.items()]


def extract_skills(text: str) -> set:
    """Return the set of canonical skills found in raw (lowercased) text."""
    if not isinstance(text, str):
        return set()
    low = text.lower()
    return {canon for rx, canon in _COMPILED if rx.search(low)}
