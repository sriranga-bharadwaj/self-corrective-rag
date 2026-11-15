# DSPy and TextGrad

DSPy is a framework from Stanford NLP for programming language models instead of hand-writing prompts. A Signature declares the inputs and outputs of a step, for example "question -> answer". A Module such as Predict or ChainOfThought implements a signature with a prompting strategy. Modules are composed into a program like layers in a neural network.

DSPy optimizers, formerly called teleprompters, compile a program against a metric and a small training set. BootstrapFewShot runs the program, keeps the traces that pass the metric and inserts them as few-shot demonstrations. BootstrapFewShotWithRandomSearch repeats this with several random candidate sets and keeps the best one. MIPROv2 also searches over the instruction text.

TextGrad was introduced by Yuksekgonul et al. in 2024 and is described as automatic differentiation via text. Instead of numeric gradients, a language model writes natural-language feedback on an output. This feedback is called a textual gradient and is propagated backwards to update the variables, such as a prompt. Its interface deliberately follows PyTorch, with variables, a loss function and an optimizer step.

Both tools replace manual trial-and-error prompt editing with an optimisation loop driven by a measurable objective.
