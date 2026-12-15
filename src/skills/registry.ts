import { existsSync, readdirSync } from 'fs';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';
import type { SkillMetadata, Skill, SkillSource } from './types.js';
import { loadSkillFromPath } from './loader.js';
import { cramerShortPath } from '../utils/paths.js';

// Get the directory of this file to locate builtin skills
const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

function scanSkillDirectory(dirPath: string, source: SkillSource): Skill[] {
  if (!existsSync(dirPath)) {
    return [];
  }

  const skills: Skill[] = [];
  const entries = readdirSync(dirPath, { withFileTypes: true });

  for (const entry of entries) {
    if (entry.isDirectory()) {
      const skillFilePath = join(dirPath, entry.name, 'SKILL.md');
      if (existsSync(skillFilePath)) {
        try {
          const skill = loadSkillFromPath(skillFilePath, source);
          skills.push(skill);
        } catch (error) {
          // Skip the invalid file, but say which one and why (a bad override would otherwise be invisible).
          console.warn(
            `[cramer-short] skipping invalid skill file ${skillFilePath}: ${error instanceof Error ? error.message : String(error)}`,
          );
        }
      }
    }
  }

  return skills;
}

/**
 * Discover all available skills from all skill directories.
 * Later sources (project > user > builtin) override earlier ones.
 *
 * @returns A fresh snapshot of validated definitions, deduplicated by name
 */
export function discoverSkills(): Skill[] {
  const definitions = new Map<string, Skill>();
  for (const [dir, source] of [[__dirname, 'builtin'], [join(process.cwd(), cramerShortPath('skills')), 'project']] as const) {
    const skills = scanSkillDirectory(dir, source);
    for (const skill of skills) {
      if (skills.some(other => other !== skill && other.name === skill.name)) {
        console.warn(`Skipping duplicate skill ${skill.name} at ${skill.path}`);
        continue;
      }
      definitions.set(skill.name, skill);
    }
  }
  return [...definitions.values()];
}

export function getSkill(name: string): Skill | undefined {
  return discoverSkills().find(skill => skill.name === name);
}

/**
 * Build the skill metadata section for the system prompt.
 * Only includes name and description (lightweight).
 *
 * @returns Formatted string for system prompt injection
 */
export function buildSkillMetadataSection(skills: SkillMetadata[] = discoverSkills()): string {

  if (skills.length === 0) {
    return 'No skills available.';
  }

  return skills
    .map((s) => {
      const params = Object.entries(s.parameters ?? {})
        .map(([name, def]) => (def.default === undefined ? name : `${name}=${String(def.default)}`));
      return `- **${s.name}**: ${s.description}${params.length > 0 ? ` (override defaults with the \`params\` object: ${params.join(', ')})` : ''}`;
    })
    .join('\n');
}

// Compatibility for callers that explicitly invalidate the old process-wide cache.
export function clearSkillCache(): void {}
