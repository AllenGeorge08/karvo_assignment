import { DemoAdapter, type RoomApi } from './demoAdapter';
import { HttpRoomApi } from './httpAdapter';

export * from './types';
export * from './errors';
export { DemoAdapter } from './demoAdapter';
export { HttpRoomApi } from './httpAdapter';
export type { RoomApi } from './demoAdapter';

/**
 * Select the adapter at the application boundary.
 *
 * Live FastAPI (same-origin `/api`, proxied by Vite in dev/preview) is the
 * default. `VITE_API_BASE_URL` overrides the base (e.g. http://localhost:8000).
 * Demo mode is explicit opt-in via `VITE_USE_DEMO=true`.
 */
export function createRoomAdapter(): RoomApi {
  const useDemo = (import.meta.env.VITE_USE_DEMO as string | undefined)?.toLowerCase() === 'true';
  if (useDemo) {
    return new DemoAdapter();
  }
  const apiBase = import.meta.env.VITE_API_BASE_URL as string | undefined;
  return new HttpRoomApi({ baseUrl: apiBase?.trim() ?? '' });
}
