library(CellChat)
args <- commandArgs()
args <- commandArgs(trailingOnly = TRUE)
type_<-args[1]

samples<-c('24samples_6-CST-3027','24samples_6-CTT-3028','24samples_8-CST-0892','24samples_8-CTT-0893','24samples_10-CST-0901','24samples_10-CTT-0902')

for(sample in samples){
    data.input<- NULL
    for(ct in c('Myeloid','Fibroblast lineage','Alveolar epithelium','Blood vessels','Lymphatic EC','Lymphoid','Mesothelium','Airway epithelium','Submucosal Gland')){
        if(!file.exists(paste0('data/cancer_analysis/',sample,'_',ct,'_',type_,'_norm.csv'))){
            next
        }
        if(is.null(data.input)){
            data.input<-read.table(paste0('data/cancer_analysis/',sample,'_',ct,'_',type_,'_norm.csv'),sep='\t',header=T,row.names=1)
            # rownames(data.input)<-paste(sample, rownames(data.input), sep="_")
        }else{
            tmp<-read.table(paste0('data/cancer_analysis/',sample,'_',ct,'_',type_,'_norm.csv'),sep='\t',header=T,row.names=1)
            # rownames(tmp)<-paste(sample, rownames(tmp), sep="_")
            data.input<-rbind(data.input,tmp)
        }
    }
    meta<-read.table(paste0('data/cancer_analysis/',sample,'_meta.csv'),sep=',',header=T,row.names=1)
    # rownames(meta)<-paste(sample, rownames(meta), sep="_")
    meta$labels<-meta$predicted.id
    meta<-meta[rownames(data.input),]

    data.input<-t(data.input)

    cellchat<-createCellChat(object = data.input, meta=meta,group.by = "labels")
    CellChatDB <- CellChatDB.human

    CellChatDB.use <- subsetDB(CellChatDB)
    cellchat@DB <- CellChatDB.use
    cellchat <- subsetData(cellchat) 
    cellchat <- identifyOverExpressedGenes(cellchat)
    cellchat <- identifyOverExpressedInteractions(cellchat)

    cellchat <- computeCommunProb(cellchat, type = "triMean")
    cellchat <- filterCommunication(cellchat, min.cells = 10)
    cellchat <- computeCommunProbPathway(cellchat)
    cellchat <- aggregateNet(cellchat)

    pdf(paste0('data/figures/',sample,'_',type_,'_cellchat.pdf'))
    groupSize <- as.numeric(table(cellchat@idents))
    par(mfrow = c(1,2), xpd=TRUE)
    netVisual_circle(cellchat@net$count, vertex.weight = groupSize, weight.scale = T, label.edge= F, title.name = "Number of interactions")
    netVisual_circle(cellchat@net$weight, vertex.weight = groupSize, weight.scale = T, label.edge= F, title.name = "Interaction weights/strength")
    
    pathways.show.all <- cellchat@netP$pathways
    for (i in 1:length(pathways.show.all)) {
        print(netAnalysis_contribution(cellchat, signaling = pathways.show.all[i]))
        print(netVisual_aggregate(cellchat, signaling = pathways.show.all[i], layout = "circle"))
    }
    dev.off()
}