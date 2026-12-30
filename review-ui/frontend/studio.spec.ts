import { test, expect } from "@playwright/test";
import path from "node:path";

// Opt in with a known multi-shot input. Runs real local models against a fresh project.
test("upload, retime, approve, reject, preview and download", async ({
  page,
}) => {
  test.skip(
    !process.env.STUDIO_CLIP,
    "Set STUDIO_CLIP and start both local servers",
  );
  test.setTimeout(1800000);
  const logs: string[] = [];
  page.on("pageerror", (err) => logs.push(err.message));
  page.on("response", (r) => {
    if (r.status() >= 400) console.log(r.status(), r.url());
  });
  await page.setViewportSize({ width: 1360, height: 970 });
  await page.goto("http://127.0.0.1:3000");
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  await button("New video").click();
  const upload = page.waitForResponse(
    (r) => r.url().endsWith("/api/upload") && r.request().method() === "POST",
  );
  await page
    .locator("input[type=file]")
    .setInputFiles(path.resolve(process.env.STUDIO_CLIP!));
  const run = (await (await upload).json()).video_id;
  console.log("Uploaded", run);
  await expect(page.getByLabel("Project", { exact: true })).toHaveValue(run, {
    timeout: 1500000,
  });
  await expect(page.locator("video")).toHaveJSProperty("readyState", 4, {
    timeout: 15000,
  });
  const shot = async (name: string) => {
    if (process.env.STUDIO_RESULTS)
      await page.screenshot({
        path: path.resolve(process.env.STUDIO_RESULTS, name + ".png"),
        fullPage: true,
      });
  };
  await shot("before");
  await expect(button("Export MP4")).toBeDisabled();
  await button("Zoom in").click();
  await button("Zoom out").click();
  const cue = button("Move narration 01");
  const box = (await cue.boundingBox())!;
  await page.mouse.move(box.x + 12, box.y + 10);
  await page.mouse.down();
  await page.mouse.move(box.x + 37, box.y + 10, { steps: 6 });
  await page.mouse.up();
  expect(
    Number(await page.getByLabel("Start seconds").inputValue()),
  ).toBeGreaterThan(0.15);
  const words = page.getByRole("textbox");
  await words.fill("A hooded figure falls.");
  await button("Listen").click();
  await expect(button("Stop")).toBeVisible({ timeout: 90000 });
  await button("Save & approve").click();
  await expect(button("Approved")).toBeVisible({ timeout: 30000 });
  await button("Next line").click();
  await button("Reject").click();
  await expect(button("Restore & approve")).toBeVisible();
  // Longer inputs have more than two lines. Keep the export gate intact.
  const count = await page.getByRole("button", { name: /^Move narration / }).count();
  for (let i = 2; i < count; i++) {
    await button("Next line").click();
    await button("Approve").click();
    await expect(button("Approved")).toBeVisible({ timeout: 30000 });
  }
  await page.reload();
  await expect(words).toHaveValue("A hooded figure falls.");
  await button("Preview mix").click();
  await expect(page.getByText("Described mix")).toBeVisible({ timeout: 90000 });
  await expect(page.locator("video")).toHaveJSProperty("paused", false);
  await button("Pause").click();
  await button("Export MP4").click();
  const link = page.getByRole("link", { name: "Download MP4" });
  await expect(link).toBeVisible({ timeout: 90000 });
  const dl = page.waitForEvent("download");
  await link.click();
  const output = await dl;
  expect(await output.failure()).toBeNull();
  if (process.env.STUDIO_RESULTS)
    await output.saveAs(
      path.resolve(process.env.STUDIO_RESULTS, "reviewed.mp4"),
    );
  await shot("after");
  await page.setViewportSize({ width: 390, height: 844 });
  await shot("mobile");
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  expect(logs).toEqual([]);
});
