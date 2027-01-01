export const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000';
export async function apiFetch(url, options = {}) {
  if (new URL(url, window.location.href).origin !== new URL(API_BASE_URL, window.location.href).origin) {
    throw new Error('Unexpected API origin');
  }
  const headers = new Headers(options.headers);
  const session = localStorage.getItem('researchSession');
  if (session) headers.set('Authorization', 'Bearer ' + session);
  const response = await fetch(url, { ...options, headers });
  if (response.status === 401) {
    localStorage.removeItem('researchSession');
    localStorage.removeItem('userId');
    localStorage.removeItem('userEmail');
  }
  return response;
}
