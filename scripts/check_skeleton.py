"""빈칸 배포본에서 과제 테스트가 지정된 미구현 함수에 도달하는지 확인한다."""

import os
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
TESTS = [f"tests/test_day{day}.py" for day in (1, 2, 3)]
STUB_FILES = {
    "split_document": "retrieval",
    "search": "retrieval",
    "plan_search": "nodes",
    "retrieve": "nodes",
    "assess": "nodes",
    "rewrite": "nodes",
    "answer": "nodes",
    "verify": "nodes",
    "abstain": "nodes",
    "route_after_assess": "graph",
    "build_graph": "graph",
    "hit_at_k": "metrics",
    "answer_accuracy": "metrics",
}


class SkeletonChecker:
    def __init__(self):
        self.collected = set()
        self.confirmed = set()
        self.problems = []

    def pytest_collection_finish(self, session):
        self.collected = {item.nodeid for item in session.items}
        for path in TESTS:
            if not any(nodeid.startswith(f"{path}::") for nodeid in self.collected):
                self.problems.append(f"{path}: 수집된 과제 테스트가 없습니다.")

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        report = (yield).get_result()
        if call.when != "call":
            if not report.passed:
                self.problems.append(f"{item.nodeid}: {call.when} 단계 {report.outcome}")
            return

        expected = list(item.iter_markers("stub"))
        if len(expected) != 1 or len(expected[0].args) != 1:
            self.problems.append(f"{item.nodeid}: 예상 빈칸을 하나 지정해야 합니다.")
            return
        name = expected[0].args[0]
        if not isinstance(name, str) or name not in STUB_FILES:
            self.problems.append(f"{item.nodeid}: 잘못된 빈칸 이름입니다.")
            return

        error = call.excinfo
        if report.failed and error is not None and type(error.value) is NotImplementedError:
            leaf = error.traceback[-1]
            path = ROOT / "qa" / f"{STUB_FILES[name]}.py"
            if error.value.args == (name,) and leaf.name == name and Path(leaf.path).resolve() == path:
                self.confirmed.add(item.nodeid)
                return

        self.problems.append(f"{item.nodeid}: {name}의 NotImplementedError 예상, 실제 {report.outcome}")


class QuietTerminal:
    """예상 실패마다 긴 추적을 출력하는 pytest 기본 보고를 끈다."""

    @pytest.hookimpl(trylast=True)
    def pytest_configure(self, config):
        reporter = config.pluginmanager.getplugin("terminalreporter")
        if reporter is not None:
            config.pluginmanager.unregister(reporter)


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    checker = SkeletonChecker()
    status = pytest.main(
        [*TESTS, "--tb=no", "--color=no", "-o", "addopts=", "-p", "no:cacheprovider"],
        plugins=[checker, QuietTerminal()],
    )
    if status != pytest.ExitCode.TESTS_FAILED:
        checker.problems.append(f"예상한 테스트 실패 종료 코드 1과 다릅니다. 실제 종료 코드 {int(status)}.")
    missing = checker.collected - checker.confirmed
    if checker.problems or missing or not checker.confirmed:
        for problem in checker.problems:
            print(problem, file=sys.stderr)
        print(f"확인한 빈칸 실패 {len(checker.confirmed)}건 / 수집 {len(checker.collected)}건", file=sys.stderr)
        return 1

    print(f"일차별 과제 테스트 {len(checker.confirmed)}건이 지정된 빈칸에서 모두 실패했습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
