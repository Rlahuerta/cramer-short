/**
 * Pure routing dispatch for src/index.tsx.
 * Extracted to make argv-based subcommand routing unit-testable.
 */

export type IndexHandlers = {
  schedule: (args: string[]) => Promise<void>;
  lab: (args: string[]) => Promise<void>;
  replayLabel: (args: string[]) => Promise<void>;
  cli: () => Promise<void>;
};

export async function routeCommand(argv: string[], handlers: IndexHandlers): Promise<void> {
  const sub = argv[2];
  if (sub === 'schedule') {
    await handlers.schedule(argv.slice(3));
  } else if (sub === 'lab') {
    await handlers.lab(argv.slice(3));
  } else if (sub === 'replay-label') {
    await handlers.replayLabel(argv.slice(3));
  } else {
    await handlers.cli();
  }
}

/** Wait for `work`, but at most `ms`: a hung cleanup must not keep a headless run alive. */
export async function withDeadline<T>(work: Promise<T>, ms: number): Promise<T | 'timeout'> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const deadline = new Promise<'timeout'>((resolve) => {
    timer = setTimeout(() => resolve('timeout'), ms);
  });
  try {
    return await Promise.race([work, deadline]);
  } finally {
    clearTimeout(timer);
  }
}
