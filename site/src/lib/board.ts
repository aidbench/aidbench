/* How a board shows its columns, by their names in `aidb`: the leaderboard's, and a task's. */
import { value } from './cells';

export interface Shown {
  label: string;
  /** columns side by side with one group share a title above theirs */
  group?: string;
  /** a lower value is better */
  lower?: boolean;
  /** a fact of the detector, not a result: no better or worse, so no tint and no arrow */
  plain?: boolean;
  /** a result where neither way is better on every set: no tint and no arrow */
  neutral?: boolean;
  /** what a reader is told on hover */
  about: string;
}

const ERROR = '±';

/** Whether a column is the standard error of the one before it, shown in that column's cells:
    `±`, and `± <metric>` for another of the table, a table's names being unique. */
export function isError(name: string): boolean {
  return name === ERROR || name.startsWith(`${ERROR} `);
}

const TPR = 'TPR';
const CLASS = 'by class';
const VERDICT = 'by own verdict';

/** How the leaderboard shows the columns of `aidb leaderboard`. A column without an entry is
    shown under its own name, untinted. */
export const COLUMNS: Record<string, Shown> = {
  size: {
    label: 'size',
    plain: true,
    about:
      'The size of the model as its authors name it, in parameters: 9B is nine billion. A ' +
      'dash is a detector without a model.',
  },
  'tpr@1%fpr': {
    label: '@ 1% FPR',
    group: TPR,
    about:
      'True positive rate at a 1% false positive rate: the share of AI text scored above the ' +
      'cut that flags 1% of an eval set’s humans, a mean over the sets. ± is its standard ' +
      'error from the sampling of rows: detectors closer than that are not told apart.',
  },
  'tpr@5%fpr': {
    label: '@ 5% FPR',
    group: TPR,
    about:
      'The same at a looser cut, one that flags 5% of the humans, on every eval set with ' +
      'humans and AI, the small ones included. ± is its standard error, as at 1%.',
  },
  auroc: {
    label: 'AUROC',
    about:
      'The chance that an AI text outscores a human one: 0.5 is a coin, 1 is perfect. Most ' +
      'detectors saturate it.',
  },
  'tpr@1%fpr generated': {
    label: 'generated',
    group: CLASS,
    about: 'TPR @ 1% FPR on text an AI wrote.',
  },
  'tpr@1%fpr edited': {
    label: 'edited',
    group: CLASS,
    about: 'TPR @ 1% FPR on text an AI edited.',
  },
  'flagged human': {
    label: 'human',
    group: VERDICT,
    lower: true,
    about: 'The share of human text its verdict flags: its false positive rate.',
  },
  'flagged ai': {
    label: 'AI',
    group: VERDICT,
    about: 'The share of AI text its verdict flags.',
  },
  'flagged humanized': {
    label: 'humanized',
    group: VERDICT,
    about: 'The share of AI text its verdict still flags after a humanizer rewrote it.',
  },
  f1: {
    label: 'F1',
    group: VERDICT,
    about:
      'Macro F1 of a three-way verdict, human, mixed or AI, against what the text is: human, ' +
      'AI-edited or AI-written. The mean of the F1 of each class, then over the eval sets. A ' +
      'dash is a detector whose verdict is only human or AI.',
  },
};

const FLAGGED = 'flagged';
const SPEARMAN = 'Spearman ρ';
const DETECTRL = 'DetectRL F1';
const CUTS = [1, 5, 0.1]; // of the humans, in percent: the cuts the tasks report a TPR at

/** The group of a cut on a task's board. */
function cut(percent: number): string {
  return `TPR @ ${percent}% FPR`;
}

/** The columns of a cut on a task's board: every AI row, then each class of them. */
function tpr(percent: number): Record<string, Shown> {
  const name = `tpr@${percent}%fpr`;
  const group = cut(percent);
  return {
    [name]: {
      label: 'all AI',
      group,
      about:
        'Of all the AI text of the set. ± is its standard error from the sampling of rows: ' +
        'detectors closer than that are not told apart.',
    },
    [`${name} edited`]: { label: 'edited', group, about: 'Of the text an AI edited.' },
    [`${name} generated`]: { label: 'generated', group, about: 'Of the text an AI wrote.' },
  };
}

/** How a task's board shows the columns of `Report.board`: the metrics the task reports, each
    by the classes of its rows. The first of them ranks the board. */
export const TASK_COLUMNS: Record<string, Shown> = {
  size: COLUMNS.size,
  ...Object.fromEntries(CUTS.flatMap((percent) => Object.entries(tpr(percent)))),
  auroc: {
    label: 'AUROC',
    about: 'The chance that an AI text of the set outscores a human one: 0.5 is a coin.',
  },
  'flagged human': {
    label: 'human',
    group: FLAGGED,
    lower: true,
    about: 'Of the human text: its false positive rate.',
  },
  'flagged edited': { label: 'edited', group: FLAGGED, about: 'Of the text an AI edited.' },
  'flagged generated': { label: 'generated', group: FLAGGED, about: 'Of the text an AI wrote.' },
  f1: {
    label: 'F1',
    about:
      'Macro F1 of a three-way verdict, human, mixed or AI, against what the text is: human, ' +
      'AI-edited or AI-written. A dash is a detector whose verdict is only human or AI.',
  },
  bypass: {
    label: 'bypass',
    lower: true,
    about:
      'The share of AI that gets past the detector in humanized text: 1 minus the share of ' +
      'AI it predicts in a text, or the texts its verdict calls human when it predicts none.',
  },
  spearman_score: { label: 'score', group: SPEARMAN, neutral: true, about: 'Of its score.' },
  spearman_amount: {
    label: 'amount',
    group: SPEARMAN,
    neutral: true,
    about: 'Of the share of AI it predicts in a text. A dash is a detector that predicts none.',
  },
  '1-gap': {
    label: '1 − gap',
    about:
      'How close the share of AI it predicts in a text is to the one the set records: 1 minus ' +
      'their mean distance. A dash is a detector that predicts none.',
  },
  f1_domain: { label: 'domain', group: DETECTRL, about: 'Over its domains.' },
  f1_llm: { label: 'LLM', group: DETECTRL, about: 'Over its generators.' },
  f1_attack: { label: 'attack', group: DETECTRL, about: 'Over its attacks.' },
};

/** What a reader is told of a group on hover. */
export const GROUPS: Record<string, string> = {
  [TPR]:
    'True positive rate: the share of AI text scored above a cut, the cut being the score ' +
    'that flags a set share of an eval set’s humans, its false positive rate.',
  [CLASS]: 'TPR @ 1% FPR of one class of AI text, on the eval sets with at least 100 rows of it.',
  [VERDICT]:
    'The detector’s own verdict, not a cut on its score: the share of text it does not call ' +
    'human, and the macro F1 of a verdict that also says mixed.',
  ...Object.fromEntries(
    CUTS.map((percent) => [
      cut(percent),
      `True positive rate at a ${percent}% false positive rate: the share of AI text scored ` +
        `above the cut that flags ${percent}% of the set’s humans.`,
    ]),
  ),
  [FLAGGED]:
    'The share of text the detector’s own verdict does not call human, not a cut on its score.',
  [SPEARMAN]:
    'Spearman’s rank correlation of a readout of the detector with a measure the set records ' +
    'for a text, such as its share of AI words. Which way is better depends on the measure.',
  [DETECTRL]:
    'The F1 of DetectRL’s own leaderboard: of the AI class at the best cut of each ' +
    'sub-setting, then the mean over the sub-settings of a kind.',
};

/** Where each cell stands in its column by rank, from -1 the worst to 1 the best; cells of one
    value share the middle of their ranks. Null for a cell without a value. */
export function standings(cells: string[], lower = false): (number | null)[] {
  const values = cells.map(value);
  const present = values.filter((found) => found !== null);
  return values.map((found) => {
    if (found === null || present.length < 2) return null;
    const below = present.filter((other) => other < found).length;
    const ties = present.filter((other) => other === found).length;
    const rank = (below + (ties - 1) / 2) / (present.length - 1); // 0 the lowest, 1 the highest
    return (lower ? -1 : 1) * (2 * rank - 1);
  });
}
