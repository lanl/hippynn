# Documentation

- `docs/source/examples/<feature>.rst`: what it is for in one or two sentences, then a short example after `Example::`, then options and limits.
  Add it to `index.rst`. Pages are short, plain and mostly code.
- `docs/source/user_guide` explains concepts. `examples/` has complete scripts which run from the command line.
- Snippets in `custom_nodes.rst` come from the tests, so edit them there.
- `CHANGELOG.rst` gets an entry for each change that a user can notice, under Breaking changes, New Features, Improvements or Bug Fixes.
  Start with the name of the thing in double backticks, and say what a user can do now. One to three lines.

## Voice

The docs talk with the reader, like a colleague who shows you how something works.

- Say "you" for what the reader wants, has or chooses: "Often you'll want to make predictions based on the model."
- Say "we" or "let's" for working through something together ("Now, let's create some nodes."), and for what the project recommends.
  If the software does something, name it: "hippynn saves a checkpoint".
- Avoid the passive voice in most circumstances. "hippynn reads the settings when you call this" is better than "The settings are read when this
  is called".
- Open with what the reader wants to do, in a sentence or two.
- Lead into each snippet with a plain sentence, and say what you assume: "Let's assume you have a ``molecule_energy`` node".
- Give the common case first. Rare cases and how it works inside come later, or not at all. Don't list every branch of the code.
- Say plainly what doesn't work, why, and what to do about it.
- Use everyday words, and explain a term when it first comes up. Contractions are fine. Skip sales words such as "robust" and "powerful".
- Say "usually" or "may" when that's the truth.
- Keep formatting light: short lists, few notes, little bold.
- Tutorials are the chattiest, pages on concepts are calmer, and tables of settings are brief. Pages on the science of a model read more like
  a paper.

For example, this is stiff:

> The Predictor class provides a robust interface for inference. Users can leverage the `batch_size` parameter to optimize memory utilization.

This is how the docs would say it:

> Once you have a trained model, you'll often want to make predictions with it. If you run out of memory, pass a ``batch_size`` to split up the work.
