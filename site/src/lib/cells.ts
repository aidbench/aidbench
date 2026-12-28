/* Reading a cell of site.json: text as `aidb site` writes it (aidbench.site.Sheet). */

/** What `aidb` prints where a cell has no value. */
export const NONE = '—';

/** Whether a cell is a share of 0..1: a value to four places. A score, an AUROC or an F1, is
    written to three, as `aidb` prints it, and stays a number. */
export function share(text: string): boolean {
  return /^\d\.\d{4}$/.test(text);
}

/** A share as a percentage to two places, by moving its point: "0.8403" is "84.03". No digit
    of it is rounded again. */
export function percent(text: string): string {
  const digits = text.replace('.', '');
  return `${Number(digits.slice(0, 3))}.${digits.slice(3)}`;
}

/** A cell as a page shows it: a share as a percentage, anything else as it is. */
export function shown(text: string): { text: string; unit: string } {
  if (!share(text)) return { text, unit: '' };
  return { text: percent(text), unit: '%' };
}

/** The number of a cell that holds one, null for a dash. */
export function value(text: string): number | null {
  return text === NONE ? null : Number(text);
}
