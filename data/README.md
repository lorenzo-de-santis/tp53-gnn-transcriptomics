# Data Availability and Expected Layout

The transcriptomic matrices are not redistributed in this repository.

## Public sources

1. **Gambardella et al. single-cell breast cancer cell-line atlas**
   <https://doi.org/10.6084/m9.figshare.15022698.v2>
2. **Kinker et al. pan-cancer cell-line scRNA-seq (SCP542)**
   <https://singlecell.broadinstitute.org/single_cell/study/SCP542/>
3. **CCLE TP53 mutation calls through cBioPortal**
   <https://www.cbioportal.org/>
4. **Fischer curated p53 target genes**
   <https://tp53.cancer.gov/target_genes>

Users are responsible for downloading and using each source under its original
terms.

## Expected processed file

The main runner expects:

```text
data/processed/real_multidataset_target.tsv.gz
```

Required metadata columns:

```text
NAME
Cell_line
canonical_cell_line
dataset_source
Pool_ID
Cancer_type
mutation_status
mutation_source
tp53_variant_count
tp53_variant_types
tp53_protein_changes
usable_single_label
drop_reason
n_cells
```

All remaining numeric columns are treated as gene-expression features.

## Reported-run checksum

```text
SHA-256: ce162ea9e2e86ac31d126fe39a82543a927e6ec54cb8dafcd5aa0dce787c0de9
Genes:   324
Rows:    88,789 before task filtering
```

The binary benchmark caps each canonical cell line at 200 cells, producing
36,686 cells from 206 lines.

## Build notes

`scripts/build_real_multidataset.py` contains the integration and canonicalization
logic. Rebuilding from source requires:

- the Gambardella `.h5ad`;
- SCP542 expression and metadata;
- locally exported SCP542 target-gene expression;
- cBioPortal sample and mutation payloads;
- an Ensembl-to-HGNC mapping;
- the Fischer target list.

The SCP542 R export helper used during the original build is not distributed
here. If the already exported target-gene table is unavailable, users must
produce an equivalent cell-by-gene table from the public SCP542 R object.

## Synthetic demo

`python scripts/make_demo_data.py` writes `data/demo_tp53.tsv.gz`. It follows the
same schema and is suitable only for execution tests, never for biological
interpretation.
