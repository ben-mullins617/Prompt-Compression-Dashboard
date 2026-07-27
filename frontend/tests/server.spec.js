import { expect, test } from "@playwright/test";

test("Vite server responds with the home page", async ({ request }) => {
  const response = await request.get("/");

  expect(response.ok()).toBe(true);
  expect(response.status()).toBe(200);
  await expect(response.text()).resolves.toContain(
    "<title>Prompt Compression Dashboard</title>",
  );
});
