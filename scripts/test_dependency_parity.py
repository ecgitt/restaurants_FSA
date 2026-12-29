"""One place declares the dependencies; `requirements.txt` and `requirements-dev.txt` are generated from it.

The image Cloud Build deploys installs `requirements.txt`. Cloud Build's test
step installs `requirements-dev.txt`. The `.venv` this repo is developed and
tested in comes from `pyproject.toml` and `uv.lock`.

These are string checks, not a resolver. They catch the drift that actually
happens: a dependency added to `pyproject.toml` and never exported, or the
runtime version changed in one of the files that name it. Verifying resolved
versions is `uv lock`'s job, and this file deliberately does not attempt it --
`uv` is not installed in the build image.
"""
import pathlib
import re
import tomllib
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
GENERATED_MARKER = 'uv export'


def normalize(name):
    """PEP 503: `Google_Cloud.BigQuery` and `google-cloud-bigquery` are one."""
    return re.sub(r'[-_.]+', '-', name).strip().lower()


def declared_dependencies():
    """The names in `[project].dependencies`, without extras or specifiers."""
    with open(REPO / 'pyproject.toml', 'rb') as f:
        project = tomllib.load(f)['project']
    return {
        normalize(re.split(r'[\[<>=!~;\s]', spec, maxsplit=1)[0])
        for spec in project['dependencies']
    }


def exported_requirements(filename='requirements.txt'):
    """The names pinned in an exported requirements file, comments and options dropped."""
    names = set()
    for line in (REPO / filename).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(('#', '-')):
            continue
        names.add(normalize(re.split(r'[\[<>=!~;\s]', line, maxsplit=1)[0]))
    return names


def lower_bound(requires_python):
    """`">=3.13"` -> `(3, 13)`. None if there is no lower bound to read."""
    match = re.search(r'>=\s*(\d+)\.(\d+)', requires_python)
    return (int(match.group(1)), int(match.group(2))) if match else None


class TestRequirementsIsGenerated(unittest.TestCase):

    def test_the_file_says_where_it_came_from(self):
        for filename, cmd in (
            ('requirements.txt', 'uv export --no-dev --no-hashes --no-emit-project -o requirements.txt'),
            ('requirements-dev.txt', 'uv export --no-hashes --no-emit-project -o requirements-dev.txt'),
        ):
            header = (REPO / filename).read_text()[:600]
            self.assertIn(
                GENERATED_MARKER,
                header,
                f'{filename} looks hand-written; regenerate it with `{cmd}`',
            )

    def test_every_declared_dependency_reaches_the_image(self):
        missing = declared_dependencies() - exported_requirements('requirements.txt')
        self.assertEqual(
            missing,
            set(),
            f'declared in pyproject.toml but absent from the image: {sorted(missing)}',
        )

    def test_dev_requirements_include_pytest_and_ruff(self):
        dev_names = exported_requirements('requirements-dev.txt')
        self.assertIn('pytest', dev_names)
        self.assertIn('ruff', dev_names)


class TestOnePythonVersion(unittest.TestCase):
    """3.13 is named across pyproject.toml, uv.lock, Dockerfile, and cloudbuild.yaml."""

    def _dockerfile_python(self):
        match = re.search(r'FROM python:(\d+)\.(\d+)', (REPO / 'Dockerfile').read_text())
        self.assertIsNotNone(match, 'Dockerfile specifies no python image')
        assert match is not None
        return (int(match.group(1)), int(match.group(2)))

    def test_pyproject_declares_the_version_the_image_runs(self):
        with open(REPO / 'pyproject.toml', 'rb') as f:
            requires = tomllib.load(f)['project'].get('requires-python')
        self.assertIsNotNone(
            requires,
            'pyproject.toml declares no requires-python, so uv locks '
            'against whatever interpreter happens to be local',
        )
        self.assertEqual(lower_bound(requires), self._dockerfile_python())

    def test_the_lockfile_was_resolved_for_it(self):
        """A lock resolved for a mismatched Python version can pin incompatible wheels."""
        match = re.search(
            r'^requires-python = "(.+)"$',
            (REPO / 'uv.lock').read_text(),
            re.MULTILINE,
        )
        self.assertIsNotNone(match, 'uv.lock declares no requires-python')
        assert match is not None
        self.assertEqual(lower_bound(match.group(1)), self._dockerfile_python())

    def test_cloud_build_tests_on_it(self):
        image = re.search(r"name: 'python:(\d+)\.(\d+)", (REPO / 'cloudbuild.yaml').read_text())
        self.assertIsNotNone(image, 'cloudbuild.yaml test step specifies no python image')
        assert image is not None
        self.assertEqual((int(image.group(1)), int(image.group(2))), self._dockerfile_python())

    def test_cloud_build_updates_fetch_weekly_job(self):
        cb = (REPO / 'cloudbuild.yaml').read_text()
        self.assertNotIn('deploy-cloud-run', cb)
        self.assertIn("id: 'update-fetch-weekly-job'", cb)
        self.assertIn("'_WEEKLY_JOB_NAME'", cb.replace('_WEEKLY_JOB_NAME:', "'_WEEKLY_JOB_NAME':"))
        self.assertIn("'--args=-m,app.cron.fetch_weekly'", cb)
        self.assertIn("'--service-account=fsa-fetch-weekly-sa@${PROJECT_ID}.iam.gserviceaccount.com'", cb)
        self.assertIn("'--task-timeout=3600s'", cb)
        self.assertEqual(
            cb.count("--image=${_REGION}-docker.pkg.dev/$PROJECT_ID/${_AR_REPO}/${_SERVICE_NAME}:$COMMIT_SHA"),
            1,
            "fetch-weekly Cloud Run Job must deploy $COMMIT_SHA (retired service must stay absent).",
        )

    def test_cloud_build_test_step_fails_fast(self):
        cb = (REPO / 'cloudbuild.yaml').read_text()
        marker = "id: 'run-tests'"
        self.assertIn(marker, cb)
        step_start = cb.index(marker)
        next_step = cb.find("\n  - name:", step_start)
        step_block = cb[step_start:] if next_step == -1 else cb[step_start:next_step]
        lines = [line.strip() for line in step_block.splitlines()]
        active_lines = [line for line in lines if line and not line.startswith('#')]
        set_idx = next(
            (i for i, line in enumerate(active_lines) if line == 'set -euo pipefail'),
            -1,
        )
        pip_idx = next(
            (i for i, line in enumerate(active_lines) if 'pip install' in line),
            -1,
        )
        pytest_idx = next(
            (i for i, line in enumerate(active_lines) if 'python -m pytest' in line),
            -1,
        )
        ruff_idx = next(
            (i for i, line in enumerate(active_lines) if 'ruff check .' in line),
            -1,
        )
        self.assertNotEqual(set_idx, -1, 'run-tests step must enable set -euo pipefail')
        self.assertGreater(pip_idx, set_idx, 'pip install must follow set -euo pipefail')
        self.assertGreater(pytest_idx, pip_idx, 'pytest must follow pip install')
        self.assertGreater(ruff_idx, pytest_idx, 'ruff check . must follow pytest')

    def test_dockerfile_runs_as_non_root_appuser(self):
        dockerfile = (REPO / 'Dockerfile').read_text()
        self.assertIn('USER appuser', dockerfile)
        self.assertIn('COPY --chown=appuser:appuser app/ /app/app/', dockerfile)


if __name__ == '__main__':
    unittest.main()
