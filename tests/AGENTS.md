# Tests

- `tests/test_<subject>.py`, with plain functions named `test_<what is true>`. Shared pieces are fixtures in `conftest.py`.
  Imports of hippynn's parts can go inside of the test.
- Tests written with an AI assistant go in `tests/slop/`. Only well-chosen, well-justified ones go in the main suite, directly in `tests/`.
  `pytest --ignore=tests/slop` runs the main suite alone. File names must differ from those in `tests/`.
- Test what the feature promises: a result that is known exactly, a symmetry, a conserved quantity, agreement between two ways to
  calculate it, a derivative against finite differences. Don't test how it is done, or the text of messages.
- Use `pytest.mark.parametrize` for variants, and `torch.testing.assert_close` for numbers, in double precision if the tolerance is tight.
- Tests take about a second. Slower ones are marked with `@pytest.mark.slow`. Tests which need a package or a GPU skip without it.
- `tests/test_build_nodes.py`, `tests/test_run_nodes.py` and `tests/test_serialization.py` cover all nodes, so add new nodes there.
