# MCP Tool Reference

## inspect_theme_package
Inspect and validate `.album-theme.zip`.
Use when the user only needs theme metadata.
No model inference is required.

## analyze_theme_package
Analyze theme reference images, freeze a Policy Set, and cache it when supported.
Avoid repeating for the same unchanged theme package when the cache is valid.

## classify_images
Classify explicit image paths against the theme package / cached policy.

## classify_directory
Batch-classify an image directory, export organized/ranked results, and checkpoint progress.

## resume_classification
Continue an interrupted directory job from its existing output/checkpoint.
Avoid repeating completed batches.

## Provider-neutral runtime

Model-backed tools support `provider=auto` and optional provider/model overrides. New users should prefer `REFERENCE_CLASSIFIER_*` environment variables. ModelScope is optional rather than required.
