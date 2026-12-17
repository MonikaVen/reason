# Experiment design

The desk compares reasoning techniques on bundled tasks. One comparison is one model. Several comparisons can share an experiment id, so their accuracies sit on the same chart and their traces stay in one log.

## What a run is

A run pairs every selected dataset with every selected technique. For each dataset the desk draws a seeded sample of tasks, then keeps a task only when the technique’s required capabilities are on that task. A technique that cannot run is skipped and is not an episode. The header counts graded episodes, not skipped pairs.

The sample size is 1 to 4 tasks per dataset. The draw is a seeded shuffle, then a prefix of that shuffle. The same seed repeats the same sample.

With every dataset and every technique selected, the compatible plans are 85 episodes at sample 1, 160 at sample 2, 222 at sample 3, and 263 at sample 4.

## What the solver is allowed to see

The task prompt is the only problem text sent to a model. The grading reference, the archive passages, and the case-memory notes are not copied into that prompt. Search, planning, belief update, and Q-learning read structured fields on the task instead of asking a model to invent the gold label.

A model call is a chat completion. The system line tells the model to treat the task text as data and to follow the requested output format. Temperature and token caps are set by the technique. The call budget on the desk is the maximum number of model calls and iterations for one episode, from 2 to 24. An episode also stops at 300 seconds, 8 tool calls by default, 8,000 total tokens, or 2,000 output tokens. Hitting a limit ends that episode as `budget_exhausted` or `partial`. The comparison continues with the next episode.

## Solvers

The desk can call one of three solvers for a run:

- Hugging Face, through `https://router.huggingface.co/v1/chat/completions`, using a token saved in the desk or `HF_TOKEN` for the app.
- OpenAI, through `https://api.openai.com/v1/chat/completions`, using a key saved in the desk or `OPENAI_API_KEY` for the app. The listed models are GPT-6 Luna, GPT-6.1 Terra, GPT-6.2 Sol, and GPT-6.3 Astra.
- Local vLLM. The desk asks `GET /v1/models` on `127.0.0.1` ports 8000–8003, or on the loopback base in `VLLM_BASE_URL`, and lists every model id that server is serving. A run uses the id you pick, and the server checks that id is still being served.

The browser never sends a model URL or a key inside the run configuration. A key saved in the desk stays in server memory until restart and is not shown again.

## Order of work

Episodes run one after another. For each episode the desk records the start time, then each reasoning step with its prompt, response, timestamp, and token counts when a model was called. After the technique stops, the answer is graded. The summary and the accuracy chart update before the next episode starts.

The curriculum switch holds a task whose difficulty is more than one stage ahead. Stages advance when recent items of the current stage clear 50 percent. Bundled tasks are difficulty 1 or 2, so the first stage already includes both.

Stop ends the series at the next check. A dropped live stream also stops the counter. Neither of those is a grade.

## How an answer is graded

Grading uses the reference that was withheld from the solver. A blank answer is incorrect. The thumbs in the desk are a separate label and do not change the automatic grade or the accuracy chart.

| Task kind | Rule |
| --- | --- |
| Number, path cost | The parsed values are equal. |
| Game of 24 | The expression uses each given number once and equals 24. |
| Entailment, span, label | The text matches the reference after case, spacing, and punctuation are stripped. |
| Belief update | The posterior is within 0.0001 of the reference. |
| Delivery plan | Running the named actions in order produces the goal fact. |

Accuracy for a technique is the number of automatically correct episodes divided by the number of graded episodes. Ungraded is not the same as incorrect: a missing world can be left ungraded. The accuracy chart treats each model in the experiment as its own color.

## Policy trainer

The trainer is one-step Q-learning on graded episodes already in the experiment. The action is the technique. It does not call a model.

The reward for an episode is 1 when the answer is correct and 0 when it is not, minus the token weight times the episode’s tokens divided by the median token count in the training rows. At weight 0 the policy follows accuracy and breaks ties toward fewer tokens. A higher weight can prefer a cheap miss over an expensive hit. When at least five tasks are present, one fifth are held out of the updates and the reported scores use only those tasks.

## Experiment id and logs

**New experiment** starts an id of the form `exp-` plus eight characters. Later runs under that id add their model to the same accuracy chart. Switching ids shows that experiment’s last trace and clears a new one.

**Export trace** downloads one JSON file for the current experiment. Each model run in it has the dataset, the number of datapoints used, every step, every prompt, timestamps, time used, and tokens used.

**Export plots** downloads a matplotlib PNG. Techniques run down the side, accuracy runs across, and each model keeps its color. The caption names the experiment, the datasets, the datapoint counts, and the techniques.
