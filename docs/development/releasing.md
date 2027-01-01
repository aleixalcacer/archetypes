# Release guide

```{admonition} This document is only relevant for Archetypes release managers.
:class: seealso

A guide for developers who are doing a Archetypes release.
```


1. Bump the version of the project using a valid bump rule (`patch`, `minor`, `major`)
  according to the release commits:

        uv version --bump [bump rule]

2. Describe the changes in `CHANGELOG.md`, and commit them:

        git commit -a -m "Getting ready for release $(uv version --short)"
        git push

3. Create a tag from `main` and push it to the Github repo. Use the next message:

        git tag -a v$(uv version --short) -m "Tagging version $(uv version --short)"
        git push --tags

4. [Create a release](https://github.com/aleixalcacer/archetypes/releases) on Github, with the changes of `CHANGELOG.md`. Do not
   mark it as a pre-release, or Github will not show it as the latest one. It tests the wheels and publishes the package on
   PyPI. To only build and test the wheels, run the workflow *Upload Python Package* by hand before creating the tag.
