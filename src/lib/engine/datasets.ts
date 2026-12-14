import type { ReasoningTask } from "./core"
import type { GridSpec } from "./search"
import { solveBayes, solveLogic, solveWord } from "./solvers"

export type Example = {
  task: ReasoningTask
  gradingReference: string
  difficulty: number
}

export type DatasetSpec = {
  id: string
  label: string
  blurb: string
  capabilities: string[]
  examples: Example[]
}

function task(
  id: string,
  dataset: string,
  prompt: string,
  taskType: string,
  capabilities: string[],
  metadata: Record<string, unknown> = {},
): ReasoningTask {
  return { taskId: id, datasetName: dataset, prompt, taskType, capabilities, metadata }
}

const WORD_CAPS = ["text_generation", "tool_access"]

const wordProblems: { id: string; prompt: string; answer: string; difficulty: number }[] = [
  ["boxes-12-4", "A shop has 12 boxes with 4 items each. How many items are there?", "48", 1],
  ["trays-8-6", "A bakery has 8 trays with 6 rolls each. How many rolls are there?", "48", 1],
  ["stickers-30-12", "Lina had 30 stickers and gave away 12. How many are left?", "18", 1],
  ["cards-45-19", "Marco had 45 cards and gave away 19. How many are left?", "26", 1],
  ["notebooks-3-6-2", "3 notebooks cost 6 dollars each and a pen costs 2. What is the total cost?", "20", 2],
  ["notebooks-4-5-3", "4 notebooks cost 5 dollars each and a pen costs 3. What is the total cost?", "23", 2],
  ["chairs-5-6-3", "There are 5 rows of 6 chairs and 3 extra chairs. How many chairs are there?", "33", 2],
  ["chairs-7-8-4", "There are 7 rows of 8 chairs and 4 extra chairs. How many chairs are there?", "60", 2],
].map(([id, prompt, answer, difficulty]) => ({
  id: String(id),
  prompt: String(prompt),
  answer: String(answer),
  difficulty: Number(difficulty),
}))

const puzzles = [
  [6, 6, 6, 6],
  [2, 2, 2, 3],
  [1, 2, 3, 8],
  [1, 3, 4, 6],
  [5, 5, 5, 1],
  [4, 6, 8, 2],
]

const logicItems = [
  {
    id: "bob-warm",
    prompt:
      "Open world.\nFacts: Bob is red. Ann is tall.\nRules: If someone is red then they are warm. If someone is tall then they are visible.\nStatement: Bob is warm.",
    answer: "true",
    difficulty: 1,
  },
  {
    id: "bob-tall",
    prompt:
      "Open world.\nFacts: Bob is red. Ann is tall.\nRules: If someone is red then they are warm. If someone is tall then they are visible.\nStatement: Bob is tall.",
    answer: "unknown",
    difficulty: 1,
  },
  {
    id: "ann-visible",
    prompt:
      "Open world.\nFacts: Bob is red. Ann is tall.\nRules: If someone is red then they are warm. If someone is tall then they are visible.\nStatement: Ann is visible.",
    answer: "true",
    difficulty: 1,
  },
  {
    id: "bob-tall-cwa",
    prompt:
      "Closed world.\nFacts: Bob is red.\nRules: If someone is red then they are warm.\nStatement: Bob is tall.",
    answer: "false",
    difficulty: 2,
  },
]

const bayesItems = [
  ["bayes-2-3", "Prior P(H) = 0.2. You observe E. P(E|H) = 0.8 and P(E|not H) = 0.1. What is P(H|E)?", "0.666667"],
  ["bayes-odds", "Prior P(H) = 0.5. You observe E. P(E|H) = 0.9 and P(E|not H) = 0.2. What is P(H|E)?", "0.818182"],
  ["bayes-quarter", "Prior P(H) = 0.25. You observe E. P(E|H) = 0.4 and P(E|not H) = 0.1. What is P(H|E)?", "0.571429"],
  ["bayes-rare", "Prior P(H) = 0.1. You observe E. P(E|H) = 0.9 and P(E|not H) = 0.05. What is P(H|E)?", "0.666667"],
] as const

const grid: GridSpec = {
  width: 4,
  height: 3,
  start: [0, 0],
  goal: [3, 0],
  walls: [
    [2, 0],
    [2, 1],
  ],
}

const operators = [
  { name: "load", pre: ["at(truck,A)", "at(pkg,A)", "empty"], del: ["empty", "at(pkg,A)"], add: ["in(truck)"] },
  { name: "driveAB", pre: ["at(truck,A)", "road(A,B)"], del: ["at(truck,A)"], add: ["at(truck,B)"] },
  { name: "driveAC", pre: ["at(truck,A)", "road(A,C)"], del: ["at(truck,A)"], add: ["at(truck,C)"] },
  { name: "unloadB", pre: ["in(truck)", "at(truck,B)"], del: ["in(truck)"], add: ["at(pkg,B)", "empty"] },
  { name: "unloadC", pre: ["in(truck)", "at(truck,C)"], del: ["in(truck)"], add: ["at(pkg,C)", "empty"] },
]

const methods = [
  { task: "deliver", pre: ["road(A,C)"], subtasks: ["load", "driveAC", "unloadC"] },
  { task: "deliver", pre: ["road(A,B)"], subtasks: ["load", "driveAB", "unloadB"] },
]

const archive = [
  { text: "The Amber Library was founded in 1894 in Kaunas." },
  { text: "Kaunas is a city on the Nemunas river." },
  { text: "The north gate log names a brass key." },
  { text: "The brass key is kept by Ieva Petrauskas." },
  { text: "Winter apples are stored in the cellar." },
]

export const DATASETS: DatasetSpec[] = [
  {
    id: "words",
    label: "Word arithmetic",
    blurb: "Multi-step counts. A direct guess sees one quantity; a procedure that combines them can finish.",
    capabilities: WORD_CAPS,
    examples: wordProblems.map((item) => ({
      difficulty: item.difficulty,
      gradingReference: item.answer,
      task: task(`words-${item.id}`, "words", item.prompt, "numeric", WORD_CAPS, { difficulty: item.difficulty }),
    })),
  },
  {
    id: "game24",
    label: "Game of 24",
    blurb: "Use each number once to make 24. Search procedures see the legal moves; a direct answer does not.",
    capabilities: ["text_generation", "searchable_state"],
    examples: puzzles.map((numbers, index) => ({
      difficulty: index < 3 ? 1 : 2,
      gradingReference: "24",
      task: task(
        `game24-${numbers.join("-")}`,
        "game24",
        `Make 24 using each of these numbers once: ${numbers.join(", ")}. Return an arithmetic expression.`,
        "expression",
        ["text_generation", "searchable_state"],
        { domain: "game24", numbers, difficulty: index < 3 ? 1 : 2 },
      ),
    })),
  },
  {
    id: "logic",
    label: "Entailment",
    blurb: "Small open-world and closed-world theories. The label is graded, not a written proof.",
    capabilities: ["text_generation"],
    examples: logicItems.map((item) => ({
      difficulty: item.difficulty,
      gradingReference: item.answer,
      task: task(`logic-${item.id}`, "logic", `${item.prompt}\nReturn True, False, or Unknown.`, "logic", ["text_generation"], {
        difficulty: item.difficulty,
      }),
    })),
  },
  {
    id: "bayes",
    label: "Belief update",
    blurb: "Priors and likelihoods are in the prompt. The Bayesian procedure updates them in code.",
    capabilities: ["text_generation", "probabilistic"],
    examples: bayesItems.map(([id, prompt, answer], index) => ({
      difficulty: index < 2 ? 1 : 2,
      gradingReference: answer,
      task: task(id, "bayes", prompt, "probabilistic", ["text_generation", "probabilistic"], { difficulty: index < 2 ? 1 : 2 }),
    })),
  },
  {
    id: "grids",
    label: "Grid paths",
    blurb: "Four-connected grids with walls. A* minimizes path cost. The goal coordinate is the task, not the answer.",
    capabilities: ["text_generation", "searchable_state"],
    examples: [
      {
        difficulty: 1,
        gradingReference: "4",
        task: task(
          "grid-open",
          "grids",
          "Walk a 3 by 3 open grid from (0,0) to (2,2). Each step costs 1. Return the path cost.",
          "path_cost",
          ["text_generation", "searchable_state"],
          {
            domain: "grid",
            grid: { width: 3, height: 3, start: [0, 0], goal: [2, 2], walls: [] } satisfies GridSpec,
            difficulty: 1,
          },
        ),
      },
      {
        difficulty: 2,
        gradingReference: "7",
        task: task(
          "grid-detour",
          "grids",
          "Walk a 4 by 3 grid from (0,0) to (3,0). Walls block (2,0) and (2,1). Each step costs 1. Return the path cost.",
          "path_cost",
          ["text_generation", "searchable_state"],
          { domain: "grid", grid, difficulty: 2 },
        ),
      },
    ],
  },
  {
    id: "archive",
    label: "Archive questions",
    blurb: "The answer sits in a passage the question does not quote. Lookup is a tool, not part of the prompt.",
    capabilities: ["text_generation", "tool_access"],
    examples: [
      {
        difficulty: 1,
        gradingReference: "Nemunas",
        task: task(
          "archive-river",
          "archive",
          "On which river is the city where the Amber Library was founded?",
          "span",
          ["text_generation", "tool_access"],
          { corpus: archive, difficulty: 1 },
        ),
      },
      {
        difficulty: 1,
        gradingReference: "1894",
        task: task(
          "archive-year",
          "archive",
          "In what year was the Amber Library founded?",
          "span",
          ["text_generation", "tool_access"],
          { corpus: archive, difficulty: 1 },
        ),
      },
      {
        difficulty: 2,
        gradingReference: "Ieva Petrauskas",
        task: task(
          "archive-keeper",
          "archive",
          "Who keeps the key named in the north gate log?",
          "span",
          ["text_generation", "tool_access"],
          { corpus: archive, difficulty: 2 },
        ),
      },
    ],
  },
  {
    id: "delivery",
    label: "Delivery planning",
    blurb: "Load, drive, unload. One route is a dead end. Replanning has to drop the blocked road.",
    capabilities: ["planning"],
    examples: [
      {
        difficulty: 1,
        gradingReference: "at(pkg,B)",
        task: task(
          "deliver-open",
          "delivery",
          "Deliver the package from A to B. Only road(A,B) is open.",
          "plan",
          ["planning"],
          {
            operators,
            methods,
            facts: ["at(truck,A)", "at(pkg,A)", "empty", "road(A,B)"],
            root: "deliver",
            difficulty: 1,
          },
        ),
      },
      {
        difficulty: 2,
        gradingReference: "at(pkg,B)",
        task: task(
          "deliver-blocked",
          "delivery",
          "Deliver the package to B. road(A,C) exists but driveAC is closed.",
          "plan",
          ["planning"],
          {
            operators,
            methods,
            facts: ["at(truck,A)", "at(pkg,A)", "empty", "road(A,B)", "road(A,C)"],
            root: "deliver",
            blocked: ["driveAC"],
            difficulty: 2,
          },
        ),
      },
    ],
  },
  {
    id: "memory",
    label: "Case memory",
    blurb: "Notes are retrieved by overlap with the question. Irrelevant notes stay in the store and should lose.",
    capabilities: ["text_generation", "memory"],
    examples: [
      {
        difficulty: 1,
        gradingReference: "brass key",
        task: task("memory-key", "memory", "What opens the north gate?", "span", ["text_generation", "memory"], {
          memories: [
            { id: "key", text: "The brass key opens the north gate." },
            { id: "apples", text: "The cellar stores winter apples and cider." },
            { id: "hours", text: "North gate hours are dusk to dawn." },
          ],
          difficulty: 1,
        }),
      },
      {
        difficulty: 1,
        gradingReference: "Ieva Petrauskas",
        task: task("memory-keeper", "memory", "Who keeps the brass key?", "span", ["text_generation", "memory"], {
          memories: [
            { id: "keeper", text: "The brass key is kept by Ieva Petrauskas." },
            { id: "log", text: "The north gate log was updated on Tuesday." },
            { id: "cellar", text: "The cellar stores winter apples and cider." },
          ],
          difficulty: 1,
        }),
      },
      {
        difficulty: 2,
        gradingReference: "ochre",
        task: task("memory-color", "memory", "What color is the archive door?", "span", ["text_generation", "memory"], {
          memories: [
            { id: "door", text: "The archive door is painted ochre." },
            { id: "roof", text: "The roof was repaired in spring." },
            { id: "lamp", text: "The lamp uses a brass fitting." },
          ],
          difficulty: 2,
        }),
      },
    ],
  },
  {
    id: "line",
    label: "Line world",
    blurb: "Three tiles, goal on the right. Tabular Q-learning trains inside the episode, then acts.",
    capabilities: ["text_generation", "trainable"],
    examples: [
      {
        difficulty: 1,
        gradingReference: "reached",
        task: task(
          "line-goal",
          "line",
          "Start at tile 0. The goal is tile 2. Actions are left and right. Did the learned policy reach the goal?",
          "label",
          ["text_generation", "trainable"],
          { difficulty: 1 },
        ),
      },
    ],
  },
]

export function datasetById(id: string) {
  return DATASETS.find((dataset) => dataset.id === id) ?? null
}

export function assertBundledAnswers() {
  for (const item of wordProblems) {
    if (solveWord(item.prompt) !== item.answer) throw new Error(`Word solver drifted on ${item.id}`)
  }
  for (const item of logicItems) {
    if (solveLogic(`${item.prompt}\nReturn True, False, or Unknown.`) !== item.answer) {
      throw new Error(`Logic solver drifted on ${item.id}`)
    }
  }
  for (const [id, prompt, answer] of bayesItems) {
    if (solveBayes(prompt) !== answer) throw new Error(`Bayes solver drifted on ${id}`)
  }
}
