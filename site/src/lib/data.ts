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

/** A paper, report, post or repository of a detector. */
export interface Link {
  kind: 'paper' | 'report' | 'blog' | 'code' | 'demo';
  url: string;
  title: string; // of a paper, its authors and venue; may be empty
}

/** A detector variant as the code describes it (aidbench.detector.Desc), with the settings of
    its own class. */
export interface Desc {
  size: string | null; // as its authors name it: "9B"; null without a model
  repo: string | null; // the weights on HF
  revision: string | null;
  base: string | null; // the model it was trained from, on HF
  base_revision?: string; // of a base the detector loads apart from its weights
  released: string | null; // the day the weights were committed, as 2026-11-30
  license: string;
  links: Link[];
  [setting: string]: unknown;
}

/** A detector variant: its description and its report tables. */
export interface Page {
  detector: string;
  variant: string;
  name: string; // as the leaderboard names its row
  stale: boolean;
  desc: Desc | null; // null for a variant the code that built the site doesn't have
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
