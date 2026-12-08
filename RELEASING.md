# Releasing datseekr to PyPI

datseekr is published by the GitHub Action `.github/workflows/publish.yml` with **Trusted Publishing**:
PyPI trusts this one workflow in this one repository. No password or API token is stored on GitHub,
on a laptop or in this repository, so there is nothing that can leak.

## One-time setup (owner only, about 5 minutes)

1. **pypi.org** (account with 2FA) → Your account → **Publishing** → *Add a new pending publisher* → GitHub:
   - PyPI Project Name: `datseekr`
   - Owner: `apostoloska21`
   - Repository name: `datseekr`
   - Workflow name: `publish.yml`
   - Environment name: `pypi`
2. **test.pypi.org** (a separate account; also enable 2FA) → same form, but Environment name: `testpypi`.
3. **GitHub** → repository Settings → Environments → *New environment*: `pypi`, then `testpypi`.
   For `pypi`, tick *Required reviewers* and add yourself: every real release then waits for your click.

## Each release

1. Raise `__version__` in `datseekr/__init__.py` and `version` in `pyproject.toml` (same number), merge to `main`.
2. Optional trial: GitHub → Actions → **publish** → *Run workflow* → uploads to TestPyPI. Check with
   `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ datseekr`.
   TestPyPI never accepts the same version twice.
3. GitHub → Releases → *Draft a new release* → tag `v<version>` (e.g. `v0.1.0`) → *Publish release*.
   The workflow runs the tests, checks the tag matches the version, builds and uploads to PyPI.
4. `pip install -U datseekr` anywhere.

A version on PyPI can never be replaced, only "yanked". If something is wrong, release the next number.
