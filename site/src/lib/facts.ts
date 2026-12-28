/* What a variant's page says of its detector, from its description in the code. */
import type { Desc } from './data';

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
