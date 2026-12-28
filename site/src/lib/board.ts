/* How the leaderboard shows the columns of `aidb leaderboard`, by their names there. */
import { value } from './cells';

export interface Shown {
  label: string;
  /** columns side by side with one group share a title above theirs */
  group?: string;
  /** a lower value is better */
  lower?: boolean;
  /** a fact of the detector, not a result: no better or worse, so no tint and no arrow */
  plain?: boolean;
  /** what a reader is told on hover */
  about: string;
}

/** The standard error of the column before it: shown in that column's cells. */
export const ERROR = '±';

const CLASS = 'by class';
const FLAGGED = 'flagged by own verdict';

/** A column without an entry is shown under its own name, untinted. */
export const COLUMNS: Record<string, Shown> = {
  size: {
    label: 'size',
    plain: true,
    about:
      'The size of the model as its authors name it, in parameters: 9B is nine billion. A ' +
      'dash is a detector without a model.',
  },
  'tpr@1%fpr': {
    label: 'TPR @ 1% FPR',
    about:
      'True positive rate at a 1% false positive rate: the share of AI text scored above the ' +
      'cut that flags 1% of an eval set’s humans, a mean over the sets. ± is its standard ' +
      'error from the sampling of rows: detectors closer than that are not told apart.',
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
  'tpr@5%fpr': {
    label: 'TPR @ 5% FPR',
    about:
      'The same at a looser cut, one that flags 5% of the humans, on every eval set with ' +
      'humans and AI, the small ones included.',
  },
  auroc: {
    label: 'AUROC',
    about:
      'The chance that an AI text outscores a human one: 0.5 is a coin, 1 is perfect. Most ' +
      'detectors saturate it.',
  },
  'flagged human': {
    label: 'human',
    group: FLAGGED,
    lower: true,
    about: 'The share of human text its verdict flags: its false positive rate.',
  },
  'flagged ai': {
    label: 'AI',
    group: FLAGGED,
    about: 'The share of AI text its verdict flags.',
  },
  'flagged humanized': {
    label: 'humanized',
    group: FLAGGED,
    about: 'The share of AI text its verdict still flags after a humanizer rewrote it.',
  },
};

/** What a reader is told of a group on hover. */
export const GROUPS: Record<string, string> = {
  [CLASS]: 'TPR @ 1% FPR of one class of AI text, on the eval sets with at least 100 rows of it.',
  [FLAGGED]: 'The share of text the detector’s own verdict does not call human.',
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
