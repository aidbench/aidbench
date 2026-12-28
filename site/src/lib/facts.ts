/* What a page says of its detector, dataset or eval set, from their descriptions in the code. */
import type { Desc, EvalSet, Link, Source } from './data';

export interface Fact {
  name: string;
  text: string;
  href?: string;
}

const HUB = 'https://huggingface.co';

/** A model on the hub, at a revision when it is pinned. */
function at(name: string, repo: string, revision?: string | null): Fact {
  return {
    name,
    text: revision ? `${repo}@${revision.slice(0, 7)}` : repo,
    href: revision ? `${HUB}/${repo}/tree/${revision}` : `${HUB}/${repo}`,
  };
}

/** The host of an address: `github.com`; empty for a text that is not one. */
export function hostOf(url: string): string {
  return url.match(/^https?:\/\/([^/]+)/)?.[1] ?? '';
}

/** An address as a page shows it: without its scheme and last slash. */
function bare(url: string): string {
  return url.replace(/^https?:\/\//, '').replace(/\/$/, '');
}

/** The papers, reports, posts, code and sites of a detector or a dataset, each named by its
    kind: a paper by its authors and venue, the rest by their address. */
function linked(links: Link[]): Fact[] {
  return links.map((link) => ({
    name: link.kind,
    text: link.title || bare(link.url),
    href: link.url,
  }));
}

/** Weights, base model, size, release day and license, then its papers, reports, posts and
    code: each only when the description has it. None for a variant without a description. */
export function facts(desc: Desc | null): Fact[] {
  if (!desc) return [];
  const found: Fact[] = [];
  if (desc.repo) found.push(at('weights', desc.repo, desc.revision));
  if (desc.base) found.push(at('base model', desc.base, desc.base_revision));
  if (desc.size) found.push({ name: 'size', text: desc.size });
  if (desc.released) found.push({ name: 'released', text: desc.released });
  if (desc.license) found.push({ name: 'license', text: desc.license });
  return [...found, ...linked(desc.links)];
}

/** A count with thousands, as `aidb` prints one. */
export function count(n: number): string {
  return n.toLocaleString('en-US');
}

/** An upstream address at the revision its source pins: a commit's tree on the hub and on
    GitHub, a version on Kaggle; the address itself on a host whose revisions have no page. */
function pinned(url: string, revision: string): string {
  const host = hostOf(url);
  if (host === 'huggingface.co' || host === 'github.com') return `${url}/tree/${revision}`;
  if (host === 'www.kaggle.com') return `${url}/versions/${revision}`;
  return url;
}

/** What a dataset is and where it is from: its key when the page is under its authors' name,
    each upstream address, at the revision the source pins when it has one upstream, its
    published build on the hub, its license, then its papers, code and project site. */
export function sourceFacts(meta: Source): Fact[] {
  const found: Fact[] = [];
  if (meta.title) found.push({ name: 'id', text: meta.name });
  const revision = meta.upstream.length === 1 ? meta.revision : null;
  for (const url of meta.upstream) {
    const text = revision ? `${bare(url)}@${revision.slice(0, 7)}` : bare(url);
    const href = revision ? pinned(url, revision) : url;
    found.push({ name: 'upstream', text, href: hostOf(url) ? href : undefined });
  }
  if (meta.snapshot) {
    const { repo, revision } = meta.snapshot;
    found.push({
      name: 'data',
      text: `${repo}@${revision.slice(0, 7)}`,
      href: `${HUB}/datasets/${repo}/tree/${revision}/${meta.name}`,
    });
  }
  if (meta.license) found.push({ name: 'license', text: meta.license });
  return [...found, ...linked(meta.links)];
}

/** The rows of an eval set by class: "2,187 human · 2,187 edited". */
export function rows(set: EvalSet): string {
  const parts = Object.entries(set.rows).map(([cls, n]) => `${count(n)} ${cls}`);
  return parts.join(' · ');
}

/** Where an eval set counts on the leaderboard, by its place in the code: at a cut on its own
    humans, or by the flag rate of its rows alone. */
const PLACES: Record<string, string> = {
  fpr1: 'at 1% FPR',
  fpr5: 'at 5% FPR',
  human: 'flagged human',
  ai: 'flagged ai',
  humanizer: 'flagged humanized',
};

/** What an eval set is: its split, its rows by class, the models of its AI rows when the
    source names them, the metric that ranks its board, and where it counts on the leaderboard. */
export function setFacts(set: EvalSet): Fact[] {
  const found: Fact[] = [
    { name: 'split', text: set.split },
    { name: 'rows', text: rows(set) },
  ];
  if (set.generators !== null) found.push({ name: 'generators', text: count(set.generators) });
  found.push({ name: 'ranked by', text: set.lead });
  const place = set.leaderboard === null ? 'not counted' : PLACES[set.leaderboard];
  found.push({ name: 'leaderboard', text: place ?? String(set.leaderboard) });
  return found;
}
