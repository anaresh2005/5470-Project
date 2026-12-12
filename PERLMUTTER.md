# Running on Perlmutter

Everyone uses their own NERSC login and clone of this repo. Questions: ask Nathnael.

## 1. Check your access

```
ssh <your-nersc-username>@perlmutter.nersc.gov
iris
```

In the `m4999_g` row, `Allocated(user)` should be higher than `Charged(user)`.
Tell Nathnael your NERSC username and whether this worked.

## 2. Test the setup

```
git clone https://github.com/anaresh2005/5470-Project.git ~/5470-Project
cd ~/5470-Project
sbatch scripts/run_harness.sbatch
```

This builds the 4-GPU harness and runs the midpoint sweep. When the job is gone from `squeue -u $USER`,
the last line of `logs/harness4-*.out` should start with `Results saved to`, and every log in that folder
ends with `PASS`.

## Good to know

- The scripts use the `debug` queue, which allows jobs of up to 30 minutes.
- Git ignores `logs/`, so keep a copy of any log behind a poster or report number.