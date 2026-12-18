# Contributors Guide
## Shared Interactive Human-AI Collaboration

Welcome to the SHARPIE project and thanks for your interest in contributing to the future of Shared Interactive Human-AI Experimentation. 

---

## 1. Code of Conduct
By participating in this project, you agree to abide by our Code of Conduct. We are committed to providing a welcoming, safe, and collaborative environment for everyone, regardless of background or experience level. Be respectful, use inclusive language, and be open to constructive feedback.
## 2. How to Contribute

### Reporting Bugs
- Use the **GitHub Issues** tab.
- Describe the bug clearly: what happened, what you expected to happen, and steps to reproduce.
- Include SHARPIE version and environment details (OS, Python version, etc.).

### Suggesting Enhancements
- Open an Issue with the tag `enhancement`.
- Explain why this feature is useful for Human-AI collaboration experiments.
- Provide a brief sketch or logic flow for the proposed interaction.

### 2. Submitting Code Changes
## 2. Getting Started
To get started with SHARPIE:
1.  **Fork the repository** to your own GitHub account.
2.  **Clone the repository** locally:
    ```bash
    git clone https://github.com/your-username/SHARPIE.git
    ```
    and follow the development installation steps.
1.  **Create a branch**: Use a descriptive name like `feature/adaptive-feedback` or `fix/latency-issue`. In case your fix includes a patch to a released version of python, please base your new branch on this version. All released versions come with a git tag.
2.  **Write Tests**: If you are adding a feature, please include unit tests. We strive for 100% test coverage. Make sure the tests pass before submitting (see Running the Tests below).
3.  **Follow Style Guides**
4.  **Submit a Pull Request (PR)**:
    - Reference the issue number (e.g., `Fixes #42`).
    - Provide a summary of your changes.
    - Tag a maintainer for review.

### Running the Tests
The tests use pytest. With the development installation (`pip install -e .[dev]`), run them from the repository root; this runs all the tests and reports the coverage:
```bash
pytest
```

## 3. Documentation
We also welcome documentation updates.
- Ensure all functions have clear docstrings.
- Documentation sources are in the `/docs` folder.
- We use Markdown for all documentation.

## 4. Your use case in the Gallery
- To share your own experimental setup with the community, contribute it to the [SHARPIE Gallery](https://github.com/hybrid-intelligence/SHARPIE_Gallery).
- To install use cases from the Gallery locally, use the built-in ``sharpie-install`` command (see the quickstart guide for details).

## 5. Community & Communication
- **Discussions**: Use the GitHub Discussions tab for high-level architectural ideas.
- **Chat**: We have no dedicated chat yet, but are planning to set one up.

## 6. Dependency Vulnerability Audit

A scheduled workflow (`.github/workflows/dependency-audit.yml`) audits SHARPIE's dependencies daily against the OSV and PyPI advisory databases, in two views:

- **Fresh install**: what a new `pip install -e .` resolves to today.
- **Production venv**: the exact versions the deployed server is running.

When known vulnerabilities are found, the pipeline fails and keeps a single open issue up to date ("Dependency audit findings", one section per view). A fully clean audit closes the issue.

### Remediating a finding

1. The issue lists the installed version and the versions that first fix each advisory.
2. Raise the affected package's floor in `requirements.txt`:
   - for a direct dependency, bump its `~=` floor (e.g. `django~=5.2.0` to `django~=5.2.19`);
   - for a transitive dependency, add an explicit constraint (e.g. `cryptography>=50.0.3`).
3. Regenerate the license report (`python scripts/generate_dependencies.py`) and commit it together with the constraint change.
4. Push to `main`: the deployment installs with `pip install -e .`, which upgrades only packages that no longer satisfy their constraints, so exactly the affected package is upgraded and everything else stays frozen.

If an advisory is deliberately accepted (no fixed release available, not exploitable here), add `--ignore-vuln <advisory-id>` to the matching audit job in `dependency-audit.yml`, with a one-line justification next to it.

---

Thank you for helping us build a better partnership between humans and AI! 
— *The SHARPIE Core Team*