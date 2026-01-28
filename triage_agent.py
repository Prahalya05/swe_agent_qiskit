# triage_agent.py - Qiskit Issue Triage Agent
# Requirements: pip install pygithub numpy scikit-learn

from github import Github
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import numpy as np
from typing import List, TypedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import os
import sys
import json

@dataclass
class IssueScore:
    number: int
    title: str
    score: float
    labels: List[str]
    comments: int
    days_open: int
    quantum_relevance: float

class QiskitTriageState(TypedDict):
    repo: str
    issues: List[IssueScore]
    top_issues: List[IssueScore]

class QiskitTriageAgent:
    def __init__(self, github_token: str):
        self.gh = Github(github_token)
        self.repo = self.gh.get_repo("Qiskit/qiskit")

        self.quantum_keywords = [
            "qubit", "circuit", "gate", "transpiler", "pulse", "backend",
            "aer", "ibmq", "noisy", "simulator", "pauli", "density matrix"
        ]

    def fetch_open_issues(self):
        issues = []
        for issue in self.repo.get_issues(state='open'):
            issues.append({
                'number': issue.number,
                'title': issue.title,
                'body': issue.body or "",
                'labels': [label.name for label in issue.labels],
                'comments': issue.comments,
                'created_at': issue.created_at
            })
        return issues

    def score_labels(self, labels: List[str]) -> float:
        priority_labels = {
            'bug': 1.0, 'priority: high': 0.9, 'critical': 0.95,
            'enhancement': 0.6, 'good first issue': 0.4,
            'help wanted': 0.3, 'stale': -0.5
        }
        score = sum(priority_labels.get(l.lower(), 0.1) for l in labels)
        return min(score, 1.0)

    def score_engagement(self, comments: int, days_open: int) -> float:
        engagement = min(comments / 10.0, 1.0)
        staleness = max(0, 1.0 - days_open / 90.0)
        return 0.6 * engagement + 0.4 * staleness

    def score_quantum_relevance(self, text: str) -> float:
        if not text:
            return 0.0

        corpus = self.quantum_keywords + [text]
        tfidf = TfidfVectorizer().fit_transform(corpus)
        similarities = cosine_similarity(tfidf[-1], tfidf[:-1])
        return float(similarities.max())

    def triage_single_issue(self, issue):
        days_open = (datetime.now(timezone.utc) - issue['created_at']).days

        total_score = (
            0.4 * self.score_labels(issue['labels']) +
            0.3 * self.score_engagement(issue['comments'], days_open) +
            0.3 * self.score_quantum_relevance(issue['title'] + " " + issue['body'])
        )

        return IssueScore(
            number=issue['number'],
            title=issue['title'],
            score=total_score,
            labels=issue['labels'],
            comments=issue['comments'],
            days_open=days_open,
            quantum_relevance=total_score
        )

    def run_triage(self, top_n=5):
        issues = self.fetch_open_issues()
        scored = [self.triage_single_issue(i) for i in issues]
        scored.sort(key=lambda x: x.score, reverse=True)

        state = {
            "repo": "Qiskit/qiskit",
            "issues": scored,
            "top_issues": scored[:top_n]
        }

        self.print_report(state)
        return state

    def print_report(self, state):
        print("\n🏆 TOP QISKIT ISSUES\n")
        for i, issue in enumerate(state["top_issues"], 1):
            print(f"{i}. #{issue.number} | {issue.score:.3f} | {issue.title[:70]}")

        print(f"\nAnalyzed {len(state['issues'])} issues")

if __name__ == "__main__":
    token = os.getenv("GH_PAT")
    if not token:
        print("❌ GH_PAT not set")
        sys.exit(1)

    agent = QiskitTriageAgent(token)
    state = agent.run_triage()

    with open("qiskit_top_issues.json", "w") as f:
        json.dump(
            [{"number": i.number, "title": i.title, "score": i.score}
             for i in state["top_issues"]],
            f, indent=2
        )
