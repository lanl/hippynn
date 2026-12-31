# Tests

- `tests/test_<subject>.py`, with plain functions named `test_<what is true>`. Shared pieces are fixtures in `conftest.py`.
  Imports of hippynn's parts can go inside of the test.
- New tests written with an AI assistant go in `tests/slop/`, see below. File names must differ from those in `tests/`.
- Test what the feature promises: a result that is known exactly, a symmetry, a conserved quantity, agreement between two ways to
  calculate it, a derivative against finite differences. Don't test how it is done, or the text of messages.
- Use `pytest.mark.parametrize` for variants, and `torch.testing.assert_close` for numbers, in double precision if the tolerance is tight.
- Tests take about a second. Slower ones are marked with `@pytest.mark.slow`. Tests which need a package or a GPU skip without it.
- `tests/test_build_nodes.py`, `tests/test_run_nodes.py` and `tests/test_serialization.py` cover all nodes, so add new nodes there.

## The slop folder

AI assistants write tests quickly, and in many cases test in extreme detail without careful enough consideration about the longevity of the test. People have to read and maintain these excessive tests. So tests written by AI agents default to `tests/slop/`. The main suite is in `tests/`, which people have reviewed, deemed important, and rely on.

- If you are an AI assistant, by default put your new test files in `tests/slop/`. Adding a new node to the lists in the main suite is fine.
- Not everything deserves a test, and having this folder doesn't change that. Add one if it would catch a mistake that is likely and that matters, and if no other test covers it.
- Only propose the best tests to go into the main suite, and get confirmation from the user first. It should be simple to read, and check something that matters to users.
- When tests in `slop` fail, it might be that the test was too rigid. If your change breaks one, find out why. Don't automatically delete it, but consider whether the library needs a fix or if the test simply reflects changed behavior. If the test needs removal, still ask the user for confirmation first.

## Running tests in parallel

Each test process starts threads for all cores, so several at once compete for the same cores and can take many times longer than they should.
Limit both pytorch and numba, since `OMP_NUM_THREADS` has no effect on numba:

```bash
export OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2
pytest & pytest --slop & pytest --backwards-compatibility & wait
```

- Keep processes times threads at or below the number of physical cores. Run fewer processes at once if there aren't enough.
- On a large Linux machine, also give each process its own cores, such as `taskset -c 0-9 pytest`.
- If tests are suddenly slow, check for this before you blame the tests or mark them as `slow`.

## Tests that don't run by default

`pytest` runs the main suite alone. Each of these options runs only its own tests, without the main suite:

- `pytest --slop` runs `tests/slop/`.
- `pytest --backwards-compatibility` runs `tests/test_backwards_compatibility.py`, which makes models with older versions and loads them.
  The table `KNOWN_FAILURES` in that file lists the failures that we accept. Ask the user before you add one.

Tests also run if you name their file or folder, such as `pytest tests/slop/test_pair_filter.py`. The options are in `conftest.py`.
