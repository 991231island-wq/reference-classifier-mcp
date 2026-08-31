# Example Session

User:
> 用 album-theme.zip 的参考标准分类 test_images，输出到 sorted_output。

Expected behavior:
1. Reuse an existing valid Frozen Policy if cached.
2. Otherwise analyze the theme package once.
3. Call `classify_directory`.
4. Report total images, counts by theme, output directory, cache hit,
   reference-analysis calls, classification calls, and actual total calls.
5. If interrupted, use `resume_classification` instead of restarting.
