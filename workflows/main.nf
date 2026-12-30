// Nextflow DSL2 template for integrating polyheb-audit v2.1.0 into production RNA-seq pipelines
nextflow.enable.dsl = 2

params.gff           = "reference.gff3"
params.mrna_fasta    = "transcripts.fa"
params.pairs         = "homoeolog_pairs.tsv"
params.rseqc_cov     = "geneBody_coverage.txt"
params.outdir        = "results_polyheb"
params.utr_cutoff    = 0.50
params.min_d_mrna    = 0.0

process POLYHEB_COVERAGE_QC {
    publishDir "${params.outdir}/01_coverage_qc", mode: 'copy'
    input:  path rseqc_cov
    output: path "coverage_qc_box1.tsv"
    script:
    """
    polyheb-audit check-coverage --rseqc ${rseqc_cov} --out coverage_qc_box1.tsv
    """
}

process POLYHEB_RESCUE_GTF {
    publishDir "${params.outdir}/02_rescue_gtf", mode: 'copy'
    input:
      path gff
      path pairs
    output:
      path "rescued_symmetric.gtf"
      path "rescue_gtf_audit.tsv"
    script:
    """
    polyheb-audit rescue-gtf \
      --gff ${gff} --pairs ${pairs} \
      --utr-cutoff ${params.utr_cutoff} \
      --min-delta-mrna ${params.min_d_mrna} \
      --out rescued_symmetric.gtf \
      --stats-out rescue_gtf_audit.tsv
    """
}

process POLYHEB_RESCUE_REF_DECOY {
    publishDir "${params.outdir}/03_rescue_ref_decoy", mode: 'copy'
    input:
      path mrna_fasta
      path pairs
    output:
      path "rescued_decoy_gentrome.fa"
      path "decoys.txt"
    script:
    """
    polyheb-audit rescue-ref \
      --fasta ${mrna_fasta} --pairs ${pairs} \
      --utr-cutoff ${params.utr_cutoff} \
      --min-delta-mrna ${params.min_d_mrna} \
      --decoy-sink INLINE \
      --decoy-names decoys.txt \
      --out rescued_decoy_gentrome.fa
    """
}

workflow {
    POLYHEB_COVERAGE_QC(Channel.fromPath(params.rseqc_cov))
    POLYHEB_RESCUE_GTF(Channel.fromPath(params.gff), Channel.fromPath(params.pairs))
    POLYHEB_RESCUE_REF_DECOY(Channel.fromPath(params.mrna_fasta), Channel.fromPath(params.pairs))
}
