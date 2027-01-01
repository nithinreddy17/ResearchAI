import { apiFetch, API_BASE_URL } from './config';

test('sends the signed session to the configured API and clears stale state', async () => {
  localStorage.setItem('researchSession', 'fixture');
  localStorage.setItem('userId', 'owner');
  global.fetch = jest.fn().mockResolvedValue({ status: 401 });
  await apiFetch(API_BASE_URL + '/history');
  expect(global.fetch.mock.calls[0][1].headers.get('Authorization')).toEqual('Bearer fixture');
  expect(localStorage.getItem('researchSession')).toBeNull();
  expect(localStorage.getItem('userId')).toBeNull();
});
test('rejects requests to unrelated origins', async () => {
  await expect(apiFetch('https://example.invalid')).rejects.toThrow('Unexpected API origin');
});
