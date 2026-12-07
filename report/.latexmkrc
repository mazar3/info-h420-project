# latexmk settings for this report. To compile, run: latexmk
#
# OneDrive sometimes truncates the auxiliary files that pdflatex writes and
# reads back (.aux, .bcf, .toc). The build then fails at random with
# "Maximum runs ... without getting stable files" or a malformed .bcf file.
# The auxiliary files are therefore written to a temporary folder that is
# deleted automatically when latexmk ends. Only the PDF is written here.
use File::Temp qw(tempdir);
$pdf_mode = 1;
$aux_dir = tempdir('latexmk-XXXXXX', TMPDIR => 1, CLEANUP => 1);
$out_dir = '.';
@default_files = ('INFOH420_Group-P13_Project-report.tex');
