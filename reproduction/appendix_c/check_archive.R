# Compare the original archive with both input tables, by named treatment and source.
root <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value=TRUE)[1])))
arg <- commandArgs(trailingOnly=TRUE)
path <- if(length(arg)) arg[1] else file.path(root, "MixSIAR_posteriors.csv")
ref <- read.csv(path)
fig <- read.csv(file.path(root, "..", "data", "C1_source.csv"))
tab <- read.csv(file.path(root, "..", "data", "C1_refits.csv"))
sp <- c(Barley="Ba", "Faba bean"="Be", Linseed="Li", "Oilseed rape"="OS", Pea="Pe", Wheat="Wh")
trt <- c("Single plant"="s", Monoculture="1", "2-species mixture"="2", "3-species mixture"="3")
key <- paste0(sp[fig$crop], "_", trt[fig$treatment], ".source", match(fig$layer, c("Shallow","Middle","Deep")))
groups <- split(ref$x, paste(ref$ID, ref$source, sep="."))
stopifnot(length(groups)==72, all(lengths(groups)==3000), !anyDuplicated(key),
          setequal(names(groups),key), setequal(key,tab$key))
mu <- vapply(groups,mean,0.0)
sig <- vapply(groups,sd,0.0)
stopifnot(max(abs(mu[key]-fig$original_MixSIAR_mean))<1e-10,
          max(abs(sig[key]-fig$original_MixSIAR_sd))<1e-10,
          max(abs(mu[tab$key]-tab$paper_mean))<1e-10)
message("All 72 archived posterior means and standard deviations agree.")
