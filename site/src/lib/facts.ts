/* What a variant's page says of its detector, from the meta that scored its results. */

export interface Fact {
  name: string;
  text: string;
  href?: string;
}

const HUB = 'https://huggingface.co';

/** Weights, base model, reference and license: each only when the meta has it. */
export function facts(meta: Record<string, unknown>): Fact[] {
  const text = (key: string): string => (typeof meta[key] === 'string' ? meta[key] : '');
  const at = (repo: string, revision: string): Fact => ({
    name: '',
    text: revision ? `${repo}@${revision.slice(0, 7)}` : repo,
    href: revision ? `${HUB}/${repo}/tree/${revision}` : `${HUB}/${repo}`,
  });
  const found: Fact[] = [];
  const repo = text('repo');
  if (repo) found.push({ ...at(repo, text('revision')), name: 'weights' });
  const base = text('base');
  if (base) found.push({ ...at(base, text('base_revision')), name: 'base model' });
  const reference = text('reference');
  if (reference && reference !== `${HUB}/${repo}`) {
    // a model card at the weights' own address says nothing the weights link doesn't
    const link = /^https?:\/\//.test(reference);
    found.push({
      name: 'reference',
      text: reference.replace(/^https?:\/\//, ''),
      href: link ? reference : undefined,
    });
  }
  const license = text('license');
  if (license) found.push({ name: 'license', text: license });
  return found;
}
