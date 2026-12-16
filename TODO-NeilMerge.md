# TODO Neil merge

Merging branch pca2d-checked into working.
These are things that need fixing. Code by code

## General comments

raise ValueError (where LBLException is available) should use LBLException - new child exception if required and used lots
raise IndexError  (where LBLException is available) should use LBLException - new child exception if required and used lots

imports inside functions --> avoid unless there is a speed up penalty to pay
- lbl.core.astro.instrument_site

Typing missing from some functions

Do not use one or two letter variables

Nearly every line should be commented (not what we are doing why we are doing it)

Lines should be no more than 80 characters, do not use "/" to break a line, prefer having long
a line broken into a few lines e.g.
part1 = long_variable_one * long_variable_two
part2 = long_variable_three / long_variabel_four
actual_variable = part1 * part2

lbl recipes should not have function and maybe functions that are just wrapped around like run_template
the main recipes should be like "cooking recipes" that call functions from elsewhere and are clear.

All python codes in pca2d and in report should be formatted like other lbl recipes/functionality
actually look at all codes added in the last commit

apero.py was meant to be functions that are exact copies as those from apero - changing e2ds to s1d to a slope vector function breaks this - so it either needs to be moved out of apero.py or reverted - are the differences required, can we use the apero ones in this function but then have changes after o rdo we need to update the apero functions?
Currently I pushed the new changes so you'd have to compare to a previous commit of the working branch. Maybe
come up with a summary of changes between the two for me (and others) to verify - remind me about this when finished that there is a todo to review apero.py changes.

For lbl/doc/full_tests/test_wrap.py  can we update each instrument so we can test the pca2d, report and other 
new features.

Update lbl/version_notes.md with the changes from the most recent commit to the previous one (read the v0.68 changes and anything after that is v0.69)


## lbl.core.astro.py

Line 219: INSTURMENT_ALIASES should not be in here it should from the class and somehow be passed here


## lbl.core.base.py

portable_name(name) should be in io.py

harps_eggs(mode) should be controlled by the instrument class (lbl.instruments.{instrument}) if necessary add a method to lbl.instruments.default and override it

same with coralie_era - should be controlled by the instrument class (not in the lbl base code)

## lbl.core.io.py

ESO_PRODUCT_KEY should not be in io.py --> if we need stuff for an ESO pipeline product then we should have a lbl.instruments.eso  and the eso instruments/mode should inherit from that - not in io (so eso_zeros_as_nan should move)
not sure how/where its used - looks like its in load_fits_multi etc but the eso_zeros_as_nan should be in called in the instrument method that calls load_fits_multi etc (and load_fits_multi etc shouldn't be used without the instrument method call)

## lbl.recipes.lbl_wrap.py

please rework THE PCA2D PRECLEANING section - its very hard to work out whats going on - functionality should not
be in recipe from here:
        # LBL's own steps, from the template to the report
        steps = dict(runparams=runparams, keyword_args=keyword_args,
                     instrument=instrument, data_dir=data_dir,
                     data_source=data_source, data_type=data_type,
                     object_teff=object_teff, blaze_corr=blaze_corr,
                     blaze_file=blaze_file)
onwards same with `_pca2d_joint`


