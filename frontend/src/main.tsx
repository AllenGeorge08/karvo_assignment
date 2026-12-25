import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
// Standalone GLB prototype page. Restore the App import/render to return to the full RoomVision app.
import { GlbPrototypePage } from './components/GlbPrototypePage';
import './styles.css';

const container = document.getElementById('root');
if (!container) {
  throw new Error('Root element #root not found');
}

createRoot(container).render(
  <StrictMode>
    <GlbPrototypePage />
  </StrictMode>,
);
