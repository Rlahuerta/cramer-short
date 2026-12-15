import { expect, it } from 'bun:test';
import { discoverSkills } from '../registry.js';
import { createSkillTool } from '../../tools/skill.js';
import { createSearchPolicy } from '../../tools/search/policy.js';
import { fixtures, tasks } from './fixtures.js';

const skills = discoverSkills().filter(skill => skill.source === 'builtin');
const tool = createSkillTool(name => skills.find(skill => skill.name === name), () => skills);

it('covers every builtin with four development and four reserved scenarios', () => {
  expect(Object.keys(tasks).sort()).toEqual(skills.map(skill => skill.name).sort());
  expect(new Set(fixtures.map(f => f.prompt)).size).toBe(128);
  for (const skill of skills) {
    expect(fixtures.filter(f => f.skill === skill.name && f.heldOut)).toHaveLength(4);
  }
});

for (const fixture of fixtures.filter(f => !f.heldOut)) {
  it(fixture.skill + ' loads for ' + fixture.kind, async () => {
    const instructions = await tool.invoke({ skill: fixture.skill, args: fixture.prompt });
    expect(instructions).toStartWith('## Skill: ' + fixture.skill);
    expect(instructions).not.toMatch(/\{\{\w+\}\}/);
    expect(createSearchPolicy(fixture.prompt).offline).toBe(fixture.kind === 'offline');
  });
}
