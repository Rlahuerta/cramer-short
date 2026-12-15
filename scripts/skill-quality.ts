/** Optional paired pilot. Run with bun scripts/skill-quality.ts --pairs 2 --model MODEL */
import { createHash } from 'node:crypto';
import { parseArgs } from 'node:util';
import { fixtures } from '../src/skills/evaluation/fixtures.js';
import { callLlm } from '../src/model/llm.js';
import { discoverSkills } from '../src/skills/registry.js';
import { createSkillTool } from '../src/tools/skill.js';

const { values } = parseArgs({ options: {
  pairs: { type: 'string' }, model: { type: 'string' }, experiment: { type: 'string', default: 'evidence' },
} });
const treatments = new Map([
  ['evidence', 'Use a compact table showing each claim, supporting observation and missing evidence.'],
  ['challenge', 'Identify the strongest available disconfirming observation.'],
  ['change', 'Separate the last verified observation from the current change.'],
  ['event', 'List competing event definitions and decide whether their conditions match.'],
]);
const treatment = treatments.get(values.experiment!);
const cases = fixtures.filter(f => !f.heldOut);
const pairs = Number(values.pairs);
if (!values.model || !treatment || !Number.isInteger(pairs) || pairs < 1 || pairs > cases.length) {
  throw Error('Specify --model, --pairs 1..64 and optionally --experiment evidence|challenge|change|event');
}
const skills = discoverSkills().filter(s => s.source === 'builtin');
const tool = createSkillTool(name => skills.find(s => s.name === name), () => skills);
const hash = (value: string) => createHash('sha256').update(value).digest('hex');
for (const fixture of cases.slice(0, pairs)) {
  const instructions = await tool.invoke({ skill: fixture.skill, args: fixture.prompt });
  const control = instructions + '\nUse only the frozen evidence supplied. Do not invent tool outputs.';
  for (const candidate of Math.random() < 0.5 ? [false, true] : [true, false]) {
    const prompt = candidate ? control + '\n' + treatment : control;
    const started = Date.now();
    const result = await callLlm(prompt, { model: values.model, thinkOverride: false });
    console.log(JSON.stringify({ model: values.model, experiment: values.experiment, skill: fixture.skill,
      fixture: hash(fixture.prompt), prompt: hash(prompt), latencyMs: Date.now() - started,
      usage: result.usage, answer: typeof result.response === 'string' ? result.response : result.response.content }));
  }
}
