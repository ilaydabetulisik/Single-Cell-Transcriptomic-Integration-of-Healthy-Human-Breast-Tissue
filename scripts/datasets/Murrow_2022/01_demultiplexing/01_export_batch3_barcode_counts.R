barcode_file <- "../GSE198732_RM.barcode.counts_Batch3_Live.rds"

obj <- readRDS(barcode_file)

cat("Object class:\n")
print(class(obj))

cat("Object dim:\n")
print(dim(obj))

obj <- as.data.frame(obj)
obj$barcode_clean <- rownames(obj)

obj <- obj[, c("barcode_clean", setdiff(colnames(obj), "barcode_clean"))]

write.table(
  obj,
  file = "batch3_live_barcode_counts.tsv",
  sep = "\t",
  quote = FALSE,
  row.names = FALSE
)

cat("Saved: batch3_live_barcode_counts.tsv\n")
cat("Rows:", nrow(obj), "\n")
cat("Columns:", ncol(obj), "\n")
