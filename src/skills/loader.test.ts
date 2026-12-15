import { describe, expect, it } from 'bun:test';
import { parseSkillFile } from './loader.js';

describe('parseSkillFile', () => {
  it('parses YAML frontmatter', () => {
    const skill = parseSkillFile('---\nname: demo\ndescription: d\n---\nbody', '/x/SKILL.md', 'builtin');
    expect(skill.name).toBe('demo');
  });

  for (const lang of ['js', 'javascript']) {
    it(`rejects ---${lang} frontmatter without evaluating it`, () => {
      const g = globalThis as { __skillPwned?: boolean };
      delete g.__skillPwned;
      const content = `---${lang}\n(globalThis.__skillPwned = true, { name: 'x', description: 'y' })\n---\nbody`;
      expect(() => parseSkillFile(content, '/x/SKILL.md', 'builtin')).toThrow(/not allowed/);
      expect(g.__skillPwned).toBeUndefined();
    });
  }
});

it('rejects invalid defaults and undeclared parameter placeholders', () => {
  const header = '---\nname: demo\ndescription: Demo\n';
  expect(() => parseSkillFile(header + 'parameters:\n  years: {type: number, description: years, min: 1, default: 0}\n---\nbody', '/demo', 'builtin')).toThrow();
  expect(() => parseSkillFile(header + '---\n{{unknown}}', '/demo', 'builtin')).toThrow();
});
