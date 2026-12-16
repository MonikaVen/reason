# Datasets

These tasks stand in for external benchmarks. GSM8K, MATH, ProofWriter, and ScienceWorld are not bundled. Each item has a difficulty of 1 or 2 and a grading reference that is not sent to the solver.

A technique runs on an item only when every capability it requires is on that item. The capabilities below are the ones the tasks actually carry.

## Word arithmetic

Eight counting problems. Capabilities: text generation and tool access. The answer is a number.

| Id | Prompt | Reference | Difficulty |
| --- | --- | --- | --- |
| boxes-12-4 | A shop has 12 boxes with 4 items each. How many items are there? | 48 | 1 |
| trays-8-6 | A bakery has 8 trays with 6 rolls each. How many rolls are there? | 48 | 1 |
| stickers-30-12 | Lina had 30 stickers and gave away 12. How many are left? | 18 | 1 |
| cards-45-19 | Marco had 45 cards and gave away 19. How many are left? | 26 | 1 |
| notebooks-3-6-2 | 3 notebooks cost 6 dollars each and a pen costs 2. What is the total cost? | 20 | 2 |
| notebooks-4-5-3 | 4 notebooks cost 5 dollars each and a pen costs 3. What is the total cost? | 23 | 2 |
| chairs-5-6-3 | There are 5 rows of 6 chairs and 3 extra chairs. How many chairs are there? | 33 | 2 |
| chairs-7-8-4 | There are 7 rows of 8 chairs and 4 extra chairs. How many chairs are there? | 60 | 2 |

Direct answer sees the whole prompt. A procedure with the calculator can compute the expression instead of guessing it. Grading compares the parsed numbers.

## Game of 24

Six puzzles. Capabilities: text generation and search. The prompt asks for an arithmetic expression that uses each number once. The reference used by search grading is the value 24, checked by evaluating the expression.

| Numbers | Difficulty |
| --- | --- |
| 6, 6, 6, 6 | 1 |
| 2, 2, 2, 3 | 1 |
| 1, 2, 3, 8 | 1 |
| 1, 3, 4, 6 | 2 |
| 5, 5, 5, 1 | 2 |
| 4, 6, 8, 2 | 2 |

Search procedures see the legal moves. A direct answer does not.

## Entailment

Four statements. Capability: text generation. The prompt says to return True, False, or Unknown. Grading matches that label as text. It does not re-prove the model’s sentence.

The stored labels come from a small forward-chaining check. Facts and rules of the form “if someone is X then they are Y” are applied until nothing new follows. In an open world, a claim that does not follow is Unknown. In a closed world, a claim that does not follow is False.

| Id | Setting | Statement | Reference | Difficulty |
| --- | --- | --- | --- | --- |
| bob-warm | Open world. Bob is red. Ann is tall. Red implies warm. Tall implies visible. | Bob is warm. | true | 1 |
| bob-tall | Same open world. | Bob is tall. | unknown | 1 |
| ann-visible | Same open world. | Ann is visible. | true | 1 |
| bob-tall-cwa | Closed world. Bob is red. Red implies warm. | Bob is tall. | false | 2 |

## Belief update

Four posterior questions. Capabilities: text generation and probabilistic reasoning. The prior and both likelihoods are in the prompt. Grading accepts a number within 0.0001 of the reference. The Bayesian technique computes the posterior in code and does not call a model.

| Id | Prior | P(E given H) | P(E given not H) | Reference | Difficulty |
| --- | --- | --- | --- | --- | --- |
| bayes-2-3 | 0.2 | 0.8 | 0.1 | 0.666667 | 1 |
| bayes-odds | 0.5 | 0.9 | 0.2 | 0.818182 | 1 |
| bayes-quarter | 0.25 | 0.4 | 0.1 | 0.571429 | 2 |
| bayes-rare | 0.1 | 0.9 | 0.05 | 0.666667 | 2 |

## Grid paths

Two grids. Capabilities: text generation and search. Each step costs 1. The answer is the path cost, not the list of coordinates.

| Id | Grid | Reference | Difficulty |
| --- | --- | --- | --- |
| grid-open | 3 by 3, from (0,0) to (2,2), no walls | 4 | 1 |
| grid-detour | 4 by 3, from (0,0) to (3,0), walls at (2,0) and (2,1) | 7 | 2 |

A* minimizes that cost. A text-only technique has to answer from the prompt.

## Archive questions

Three questions. Capabilities: text generation and tool access. The passages are a tool corpus, not part of the prompt. Grading is a text match on the span.

Passages:

- The Amber Library was founded in 1894 in Kaunas.
- Kaunas is a city on the Nemunas river.
- The north gate log names a brass key.
- The brass key is kept by Ieva Petrauskas.
- Winter apples are stored in the cellar.

| Id | Question | Reference | Difficulty |
| --- | --- | --- | --- |
| archive-river | On which river is the city where the Amber Library was founded? | Nemunas | 1 |
| archive-year | In what year was the Amber Library founded? | 1894 | 1 |
| archive-keeper | Who keeps the key named in the north gate log? | Ieva Petrauskas | 2 |

The river question needs two passages. The keeper question needs the log and the keeper note.

## Delivery planning

Two planning problems. Capability: planning only, so text techniques do not run here. The answer is a comma-separated action list. Grading runs those actions and checks that the package ends at B.

Operators are load, driveAB, driveAC, unloadB, and unloadC. The compound task `deliver` has two methods: load, driveAC, unloadC when `road(A,C)` holds, and load, driveAB, unloadB when `road(A,B)` holds.

| Id | Situation | Goal fact | Difficulty |
| --- | --- | --- | --- |
| deliver-open | Only `road(A,B)` is open. | `at(pkg,B)` | 1 |
| deliver-blocked | `road(A,B)` and `road(A,C)` exist, and `driveAC` is closed. | `at(pkg,B)` | 2 |

The open item is load, driveAB, unloadB. The blocked item still has the open road to B. Replanning has to drop `driveAC` and take that road.

## Case memory

Three questions. Capabilities: text generation and memory. Notes are stored on the task and ranked by overlap. They are not written into the model prompt. Grading matches the span.

| Id | Question | Relevant note | Reference | Difficulty |
| --- | --- | --- | --- | --- |
| memory-key | What opens the north gate? | The brass key opens the north gate. | brass key | 1 |
| memory-keeper | Who keeps the brass key? | The brass key is kept by Ieva Petrauskas. | Ieva Petrauskas | 1 |
| memory-color | What color is the archive door? | The archive door is painted ochre. | ochre | 2 |

Each item also stores distractors about apples, hours, logs, roofs, or lamps. Those notes should rank below the relevant one.

## Line world

One item. Capabilities: text generation and learning. Three tiles in a line. The agent starts at tile 0. The goal is tile 2. Actions are left and right.

The question asks whether the learned policy reached the goal. The reference is `reached`. Tabular Q-learning trains inside the episode and then follows the greedy policy. A text technique can only answer from the prompt. It does not see the learned values.
