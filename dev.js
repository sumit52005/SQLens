import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import fs from 'node:fs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// Resolve Python uvicorn executable
let uvicornPath = path.join(__dirname, 'backend', 'venv', 'Scripts', 'uvicorn.exe');
if (!fs.existsSync(uvicornPath)) {
  uvicornPath = path.join(__dirname, 'backend', 'venv', 'bin', 'uvicorn');
}

console.log('\x1b[36m%s\x1b[0m', '================================================');
console.log('\x1b[36m%s\x1b[0m', '   Starting SQLens Backend + Frontend Servers   ');
console.log('\x1b[36m%s\x1b[0m', '================================================');

// 1. Launch FastAPI Backend
console.log('\x1b[32m%s\x1b[0m', '-> Starting Python Backend on http://127.0.0.1:8000 ...');
const backend = spawn(uvicornPath, ['app.main:app', '--app-dir', 'backend', '--host', '127.0.0.1', '--port', '8000', '--reload'], {
  stdio: 'inherit',
  shell: true,
  cwd: __dirname
});

// 2. Launch Vite Frontend
console.log('\x1b[34m%s\x1b[0m', '-> Starting Vite Frontend on http://localhost:5173 ...');
const viteCmd = process.platform === 'win32' ? 'npx.cmd' : 'npx';
const frontend = spawn(viteCmd, ['vite'], {
  stdio: 'inherit',
  shell: true,
  cwd: __dirname
});

backend.on('error', (err) => {
  console.error('\x1b[31m%s\x1b[0m', 'Backend process error:', err.message);
});

frontend.on('error', (err) => {
  console.error('\x1b[31m%s\x1b[0m', 'Frontend process error:', err.message);
});

function cleanup() {
  console.log('\nShutting down SQLens servers...');
  try { backend.kill(); } catch (e) {}
  try { frontend.kill(); } catch (e) {}
  process.exit();
}

process.on('SIGINT', cleanup);
process.on('SIGTERM', cleanup);

