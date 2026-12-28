/* Reading a cell of site.json: the text `aidb` prints (aidbench.format.formatter.Formatter). */

/** What `aidb` prints where a cell has no value. */
export const NONE = '—';

/** Columns that stay a number: an AUROC, an F1, a correlation or a closeness is not a share of
    anything. */
const SCORES = /^(auroc|f1(_\w+)?|spearman_\w+|1-gap)$/;

/** Whether a cell is a share of 0..1: a value to three places, as `aidb` prints a float. */
export function share(text: string): boolean {
  return /^\d\.\d{3}$/.test(text);
}

/** A share as a percentage to one place, by moving its point: "0.840" is "84.0". No digit of
    it is rounded again, so a page cannot differ from the terminal. */
export function percent(text: string): string {
  const digits = text.replace('.', '');
  return `${Number(digits.slice(0, 3))}.${digits[3]}`;
}

/** A cell as a page shows it: a share as a percentage, unless its column is a score. */
export function shown(text: string, column: string): { text: string; unit: string } {
  if (!share(text) || SCORES.test(column)) return { text, unit: '' };
  return { text: percent(text), unit: '%' };
}

/** The number of a cell that holds one, null for a dash. */
export function value(text: string): number | null {
  return text === NONE ? null : Number(text);
}
