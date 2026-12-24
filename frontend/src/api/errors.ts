/** Explicit error types for the frontend API boundary. */

export class RoomApiError extends Error {
  readonly code: string;
  readonly status?: number;
  readonly details?: Record<string, unknown> | null;

  constructor(
    message: string,
    options: { code: string; status?: number; details?: Record<string, unknown> | null },
  ) {
    super(message);
    this.name = 'RoomApiError';
    this.code = options.code;
    this.status = options.status;
    this.details = options.details;
  }
}

/**
 * Thrown when a workflow needs a backend endpoint that is not available in the
 * current adapter (for example upload/calibration persistence in demo mode).
 * Never used to fake a successful mutation.
 */
export class BackendUnavailableError extends RoomApiError {
  constructor(message: string) {
    super(message, { code: 'BACKEND_UNAVAILABLE' });
    this.name = 'BackendUnavailableError';
  }
}
