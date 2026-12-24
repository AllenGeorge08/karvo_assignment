import { readFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../components/ViewerPanel', () => ({
  ViewerPanel: () => <div data-testid="viewer-mock">3D viewer (mocked in jsdom)</div>,
}));

import App from '../App';

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const demoRoot = path.join(frontendRoot, 'public/demo');

function createDiskFetch(): typeof fetch {
  return vi.fn(async (input: RequestInfo | URL) => {
    const raw = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const relative = raw.replace(/^\/demo\//, '');
    const file = path.join(demoRoot, relative);
    if (!existsSync(file)) return new Response('not found', { status: 404 });
    return new Response(readFileSync(file), { status: 200 });
  }) as unknown as typeof fetch;
}

describe('App demo flow', () => {
  beforeEach(() => {
    vi.stubEnv('VITE_USE_DEMO', 'true');
    vi.stubGlobal('fetch', createDiskFetch());
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
  });

  it('auto-loads the synced demo room, shows dimensions/floor plan and honest upload state', async () => {
    render(<App />);

    expect(await screen.findByTestId('room-status')).toHaveTextContent('Ready');
    expect(screen.getByTestId('adapter-mode')).toHaveTextContent('DEMO ASSETS');
    expect(screen.getByTestId('viewer-mock')).toBeInTheDocument();
    expect(screen.getByTestId('floorplan-width-label')).toHaveTextContent('10.00 ft (X)');
    expect(screen.getByTestId('floorplan-length-label')).toHaveTextContent('20.00 ft (Z)');
    expect(screen.getByTestId('demo-upload-notice')).toHaveTextContent(/No video is uploaded/);

    // Editing the draft updates the floor plan and dimension cards immediately
    // as an explicit unapplied preview, without pretending the GLB changed.
    fireEvent.change(screen.getByTestId('draft-width'), { target: { value: '12' } });
    expect(screen.getByTestId('floorplan-width-label')).toHaveTextContent('12.00 ft (X)');
    expect(screen.getByTestId('floorplan-draft-notice')).toBeInTheDocument();
    expect(screen.getByTestId('dimension-draft-notice')).toBeInTheDocument();
    expect(screen.getAllByText(/draft preview · GLB unchanged/).length).toBe(2);

    // Resetting returns the diagrams to the actual GLB dimensions.
    fireEvent.click(screen.getByText('Reset to scene values'));
    expect(screen.getByTestId('floorplan-width-label')).toHaveTextContent('10.00 ft (X)');
    expect(screen.queryByTestId('floorplan-draft-notice')).not.toBeInTheDocument();

    // Selecting a file is accepted locally but clearly not uploaded.
    const input = screen.getByTestId('upload-input') as HTMLInputElement;
    const file = new File(['video-bytes'], 'my-tour.mp4', { type: 'video/mp4' });
    fireEvent.change(input, { target: { files: [file] } });
    expect(await screen.findByText(/not uploaded or processed in demo mode/i)).toBeInTheDocument();
    expect(screen.getByTestId('upload-state')).toHaveTextContent('Demo room loaded');

    // Extracted frames and keyframe badge are available for inspection.
    fireEvent.click(screen.getByTestId('tab-frames'));
    expect(await screen.findByTestId('frame-thumb-frame_0001')).toBeInTheDocument();
    expect(screen.getByTestId('point-readout')).toBeInTheDocument();

    // Panorama tab renders the optional 2D panorama from actual artifacts.
    fireEvent.click(screen.getByTestId('tab-panorama'));
    expect(await screen.findByAltText('Panorama panorama_0001')).toBeInTheDocument();
  });
});
