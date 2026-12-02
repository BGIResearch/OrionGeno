"""NCBI coding grammar for inference, independent of reference annotations."""
from functools import lru_cache
import os


def genetic_code_id(value):
    """Validate an explicit NCBI table before starting model/GPU workers."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f'Invalid NCBI genetic code: {value!r}')
    if isinstance(value, str) and not value.strip().isdigit():
        raise ValueError(f'Invalid NCBI genetic code: {value!r}')
    table_id = int(value)
    genetic_code_codons(table_id)
    return table_id


@lru_cache(maxsize=32)
def genetic_code_codons(table_id=1):
    """Return immutable start/stop weights; table 1 keeps the legacy grammar.

    Tables with context-dependent dual coding need a separate terminal/internal
    stop model. Reject them rather than forbidding legitimate internal codons.
    """
    if isinstance(table_id, bool) or not isinstance(table_id, int):
        raise ValueError(f'Invalid NCBI genetic code: {table_id!r}')
    if table_id == 1:
        return (('ATG', 1.0),), (('TAG', .34), ('TAA', .33), ('TGA', .33))
    from Bio.Data import CodonTable
    try:
        table = CodonTable.unambiguous_dna_by_id[table_id]
    except KeyError as error:
        raise ValueError(f'Unsupported NCBI genetic code: {table_id}') from error
    dual = set(table.stop_codons) & set(table.forward_table)
    if dual:
        raise ValueError(f'NCBI genetic code {table_id} has context-dependent dual-coding stops '
                         f'{sorted(dual)}; this HMM requires unambiguous stop codons.')
    start = tuple((codon, 1.0 / len(table.start_codons)) for codon in sorted(table.start_codons))
    if set(table.stop_codons) == {'TAA', 'TAG', 'TGA'}:
        stop = genetic_code_codons(1)[1]
    else:
        stop = tuple((codon, 1.0 / len(table.stop_codons)) for codon in sorted(table.stop_codons))
    return start, stop


def add_genetic_code_argument(parser):
    import argparse
    def parse(value):
        try:
            return genetic_code_id(value)
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from error
    parser.add_argument('--genetic-code', type=parse,
                        default=os.environ.get('ORIONGENO_GENETIC_CODE', '1'),
                        help='NCBI genetic code for all input records (default: 1, legacy ATG policy). '
                             'Use 6 for Tetrahymena. Split records with different codes into separate runs; '
                             'context-dependent dual-coding tables are not supported.')
