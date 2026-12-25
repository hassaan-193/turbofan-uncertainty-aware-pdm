# Files to try the upload page with

Made by `python -m scripts.make_samples` from training engines only. In each set these are the three engines of median life among the hold-out engines of the seed-0 split, which the seed-0 model was not fitted or calibrated on. They are chosen by their life alone, never by what a model says about them, and each is cut part-way through its life. The true remaining life at the last record is given to compare with the estimate; estimates stop at 125 cycles, shown as "125 or more".

No fault was added to these files. The sensor checks can still raise a false alarm (a healthy sensor reported as biased, stuck or spiking, which can even withhold the RUL), and a 90 % interval can miss the true value.

The upload page is shown to the data engineer. With the model set to Automatic, a file with one operating condition is scored by the FD003 model when it is installed (FD001 and FD003 share that condition); choose FD001 in the list to use the FD001 model.

- `fd001_one_condition.csv` (CSV with a header, one operating condition): engine 80: cycles 1-74, 111 left; engine 32: cycles 1-143, 48 left; engine 55: cycles 1-179, 14 left.
- `fd003_one_condition.txt` (NASA text format, one operating condition, two fault types): engine 64: cycles 1-78, 117 left; engine 89: cycles 1-155, 52 left; engine 57: cycles 1-200, 15 left.
- `fd004_several_conditions.txt` (NASA text format, six operating conditions, two fault types): engine 15: cycles 1-90, 134 left; engine 169: cycles 1-170, 57 left; engine 8: cycles 1-214, 16 left.
