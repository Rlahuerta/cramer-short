import { z } from 'zod';
import { readFileSync } from 'fs';
import matter from 'gray-matter';
import type { Skill, SkillMetadata, SkillSource } from './types.js';

const parameter = z.object({
  type: z.enum(['number', 'string', 'boolean']),
  description: z.string().trim().min(1).max(2048),
  default: z.union([z.number().finite(), z.string().max(10000), z.boolean()]).optional(),
  min: z.number().finite().optional(),
  max: z.number().finite().optional(),
  integer: z.boolean().optional(),
  required: z.boolean().optional(),
}).strict().refine(def => {
  const { min, max, default: value } = def;
  if (def.type !== 'number' && (min !== undefined || max !== undefined || def.integer)) return false;
  if (min !== undefined && max !== undefined && min > max) return false;
  if (value === undefined) return true;
  return typeof value === def.type && (typeof value !== 'number' ||
    ((!def.integer || Number.isInteger(value)) && (min === undefined || value >= min) && (max === undefined || value <= max)));
}, 'Invalid bounds or default');

const parameters = z.record(z.string().max(128).regex(/^\w+$/), parameter);

const rejectJsFrontmatter = (): never => {
  throw new Error('JavaScript frontmatter is not allowed in skill files');
};
/** gray-matter's built-in js/javascript engines eval() the frontmatter; disable them. */
const MATTER_OPTIONS = { engines: { js: rejectJsFrontmatter, javascript: rejectJsFrontmatter } };

/**
 * Parse a SKILL.md file content into a Skill object.
 * Extracts YAML frontmatter (name, description) and the markdown body (instructions).
 *
 * @param content - Raw file content
 * @param path - Absolute path to the file (for reference)
 * @param source - Where this skill came from
 * @returns Parsed Skill object
 * @throws Error if required frontmatter fields are missing
 */
export function parseSkillFile(content: string, path: string, source: SkillSource): Skill {
  const { data, content: instructions } = matter(content, MATTER_OPTIONS);

  // Validate required frontmatter fields
  if (typeof data.name !== 'string' || !/^[a-z0-9_-]{1,256}$/i.test(data.name)) {
    throw new Error(`Skill at ${path} is missing required 'name' field in frontmatter`);
  }
  if (typeof data.description !== 'string' || !data.description.trim() || data.description.length > 4096) {
    throw new Error(`Skill at ${path} is missing required 'description' field in frontmatter`);
  }

  const parsed = parameters.safeParse(data.parameters === undefined ? {} : data.parameters);
  if (!parsed.success) throw new Error(`${path}: ${parsed.error.message}`);
  for (const [, name] of instructions.matchAll(/\{\{(\w+)\}\}/g)) {
    if (!Object.hasOwn(parsed.data, name)) throw new Error(`${path}: undeclared parameter ${name}`);
  }
  return {
    name: data.name,
    description: data.description,
    path,
    source,
    instructions: instructions.trim(),
    ...(data.parameters !== undefined ? { parameters: parsed.data } : {}),
  };
}

/**
 * Load a skill from a file path.
 *
 * @param path - Absolute path to the SKILL.md file
 * @param source - Where this skill came from
 * @returns Parsed Skill object
 * @throws Error if file cannot be read or parsed
 */
export function loadSkillFromPath(path: string, source: SkillSource): Skill {
  const content = readFileSync(path, 'utf-8');
  return parseSkillFile(content, path, source);
}

/**
 * Extract just the metadata from a skill file without loading full instructions.
 * Used for lightweight discovery at startup.
 *
 * @param path - Absolute path to the SKILL.md file
 * @param source - Where this skill came from
 * @returns Skill metadata (name, description, path, source)
 */
export function extractSkillMetadata(path: string, source: SkillSource): SkillMetadata {
  const { instructions: _body, ...metadata } = loadSkillFromPath(path, source);
  return metadata;
}
