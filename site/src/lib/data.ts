/* The site's data: src/data/site.json, as `aidb site` writes it (aidbench.site.Site). */
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';

/** A table, its cells text: a share to four places, anything else as it is shown. */
export interface Sheet {
  title: string;
  columns: string[];
  rows: string[][]; // the first cell names the row
  /** what each row is of, the path of its page under `detector/` or `dataset/`; may be empty */
  keys: string[];
  footer: string[];
  note: string;
}

/** A paper, report, post, repository, demo or project site of a detector or a dataset. */
export interface Link {
  kind: 'paper' | 'report' | 'blog' | 'code' | 'demo' | 'site';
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
export interface Variant {
  detector: string;
  variant: string;
  name: string; // as the leaderboard names its row
  desc: Desc | null; // null for a variant the code that built the site doesn't have
  tables: Sheet[];
}

/** A source as the code describes it (aidbench.source.SourceMeta). */
export interface Source {
  name: string; // its key: in a page's path, in an `aidb` command
  title: string; // as its authors spell it; empty for a source without one
  description: string; // one line
  upstream: string[]; // the addresses it is built from
  revision: string | null; // of the upstream
  license: string;
  citation: string; // BibTeX; may be empty
  links: Link[]; // its papers, code and project site
  splits: string[];
  snapshot: { repo: string; revision: string } | null; // its published build on HF
}

/** A task of a dataset: what its rows are and its board. */
export interface EvalSet {
  name: string;
  split: string;
  lead: string; // the metric that ranks its board
  leaderboard: string | null; // its place on the leaderboard; null: it counts in no column
  rows: Record<string, number>; // per class, the classes it has
  generators: number | null; // the models of its AI rows; null when the source names none
  board: Sheet; // a row per variant
}

/** A source and its tasks that have results. */
export interface Dataset {
  meta: Source;
  sets: EvalSet[];
}

export interface Site {
  version: string;
  origin: string; // where the results are from; empty for a local folder
  leaderboard: Sheet;
  variants: Variant[];
  datasets: Dataset[];
}

const FILE = resolve(process.cwd(), 'src/data/site.json');

function load(): Site {
  if (!existsSync(FILE)) {
    throw new Error(`${FILE} is missing: run \`aidb site\` in the repository root first`);
  }
  return JSON.parse(readFileSync(FILE, 'utf8')) as Site;
}

export const site = load();

/** The code. */
export const REPO = 'https://github.com/aidbench/aidbench';
/** The builds of the datasets and the results, on the hub. */
export const HUB_ORG = 'https://huggingface.co/aidbench';

/** A version of the package as a page names it, without its local part, and where it is: the
    tag of a release, or the commit that the local part of a build between two releases names. */
export function release(version: string): { text: string; href: string } {
  const [text, local = ''] = version.split('+');
  const commit = local.match(/^g([0-9a-f]+)/)?.[1];
  return { text, href: commit ? `${REPO}/commit/${commit}` : `${REPO}/releases/tag/v${text}` };
}

/** A path of the site under its base, which publishing may set. */
export function href(path: string): string {
  return `${import.meta.env.BASE_URL.replace(/\/$/, '')}/${path}`;
}

/** A row's key as a path: its segments escaped. */
function path(key: string): string {
  return key.split('/').map(encodeURIComponent).join('/');
}

/** The page of a variant, by the key of its rows: `<detector>/<variant>`. */
export function variantHref(key: string): string {
  return href(`detector/${path(key)}/`);
}

/** The board of an eval set, by the key of its rows: `<source>/<task>`. */
export function evalHref(key: string): string {
  return href(`dataset/${path(key)}/`);
}

/** A dataset as a page names it: its authors' name for it, or its key without one. */
export function titled(meta: Source): string {
  return meta.title || meta.name;
}

/** The page of a dataset, by its source's name. */
export function datasetHref(name: string): string {
  return href(`dataset/${path(name)}/`);
}
