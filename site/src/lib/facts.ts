/* What a page says of its detector, dataset or eval set, from their descriptions in the code. */
import type { Desc, EvalSet, Source } from './data';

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
  for (const link of desc.links) {
    const text = link.title || link.url.replace(/^https?:\/\//, '').replace(/\/$/, '');
    found.push({ name: link.kind, text, href: link.url });
  }
  return found;
}

/** A count with thousands, as `aidb` prints one. */
export function count(n: number): string {
  return n.toLocaleString('en-US');
}

/** Where a dataset is from: its upstream as the code words it, at the revision it pins, its
    published build on the hub, and its license. */
export function sourceFacts(meta: Source): Fact[] {
  const found: Fact[] = [];
  if (meta.upstream) {
    const pinned = meta.revision ? `@${meta.revision.slice(0, 7)}` : '';
    found.push({ name: 'upstream', text: `${meta.upstream}${pinned}` });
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
  return found;
}

/** The rows of an eval set by class: "2,187 human · 2,187 edited". */
export function rows(set: EvalSet): string {
  const parts = Object.entries(set.rows).map(([cls, n]) => `${count(n)} ${cls}`);
  return parts.join(' · ');
}

/** What an eval set is: its split, its rows by class, the models of its AI rows when the
    source names them, and the metric that ranks its board. */
export function setFacts(set: EvalSet): Fact[] {
  const found: Fact[] = [
    { name: 'split', text: set.split },
    { name: 'rows', text: rows(set) },
  ];
  if (set.generators !== null) found.push({ name: 'generators', text: count(set.generators) });
  found.push({ name: 'ranked by', text: set.lead });
  return found;
}
