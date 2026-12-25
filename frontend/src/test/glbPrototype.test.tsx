import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { GlbPrototypePage } from '../components/GlbPrototypePage';

vi.mock('../components/ViewerPanel', () => ({
  ViewerPanel: ({
    glbUrl,
    glbBuffer,
    glbSizeBytes,
  }: {
    glbUrl: string | null;
    glbBuffer?: ArrayBuffer | null;
    glbSizeBytes?: number;
  }) => (
    <div
      data-testid="viewer-mock"
      data-glb-url={glbUrl ?? ''}
      data-glb-buffer={glbBuffer ? String(glbBuffer.byteLength) : ''}
      data-size={glbSizeBytes ?? ''}
    />
  ),
}));

describe('GlbPrototypePage', () => {
  it('loads the sample scene.glb by default', () => {
    render(<GlbPrototypePage />);
    expect(screen.getByTestId('viewer-mock').getAttribute('data-glb-url')).toBe('/scene.glb');
  });

  it('loads a URL from the input', () => {
    render(<GlbPrototypePage />);
    fireEvent.change(screen.getByLabelText('GLB URL'), {
      target: { value: '/other.glb' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Load URL' }));
    expect(screen.getByTestId('viewer-mock').getAttribute('data-glb-url')).toBe('/other.glb');
  });

  it('rejects non-.glb files without replacing the current scene', () => {
    render(<GlbPrototypePage />);
    const fileInput = document.querySelector('input[type="file"]') as HTMLInputElement;
    const file = new File(['hello'], 'notes.txt', { type: 'text/plain' });
    fireEvent.change(fileInput, { target: { files: [file] } });
    expect(screen.getByRole('alert').textContent).toContain('Unsupported file');
    expect(screen.getByTestId('viewer-mock').getAttribute('data-glb-url')).toBe('/scene.glb');
  });

  it('loads a local .glb through an ArrayBuffer', async () => {
    render(<GlbPrototypePage />);
    const fileInput = document.querySelector('input[type="file"]') as HTMLInputElement;
    const bytes = new Uint8Array([1, 2, 3]);
    const file = new File([bytes], 'room.glb', {
      type: 'model/gltf-binary',
    });
    if (typeof file.arrayBuffer !== 'function') {
      Object.defineProperty(file, 'arrayBuffer', {
        value: async () => bytes.buffer,
      });
    }
    fireEvent.change(fileInput, { target: { files: [file] } });

    const viewer = screen.getByTestId('viewer-mock');
    await waitFor(() => {
      expect(viewer.getAttribute('data-glb-url')).toBe('room.glb');
    });
    expect(viewer.getAttribute('data-glb-buffer')).toBe('3');
    expect(viewer.getAttribute('data-size')).toBe('3');
  });
});
