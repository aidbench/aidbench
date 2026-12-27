/* The site's data: src/data/site.json, as `aidb site` writes it (aidbench.site.Site). */
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';

/** A table, its cells already the text to show. */
export interface Sheet {
  title: string;
  columns: string[];
  rows: string[][]; // the first cell names the row
  footer: string[];
  note: string;
}

/** A detector variant: the meta that scored its results and its report tables. */
export interface Page {
  detector: string;
  variant: string;
  stale: boolean;
  meta: Record<string, unknown>;
  tables: Sheet[];
}

export interface Site {
  version: string;
  origin: string; // where the results are from; empty for a local folder
  leaderboard: Sheet;
  variants: Page[]; // in the leaderboard's order: its row i is of variant i
}

const FILE = resolve(process.cwd(), 'src/data/site.json');

function load(): Site {
  if (!existsSync(FILE)) {
    throw new Error(`${FILE} is missing: run \`aidb site\` in the repository root first`);
  }
  return JSON.parse(readFileSync(FILE, 'utf8')) as Site;
}

export const site = load();

/** A path of the site under its base, which publishing may set. */
export function href(path: string): string {
  return `${import.meta.env.BASE_URL.replace(/\/$/, '')}/${path}`;
}

/** The page of a variant. */
export function pageHref(page: Page): string {
  const segments = [page.detector, page.variant].map(encodeURIComponent);
  return href(`detector/${segments.join('/')}/`);
}
